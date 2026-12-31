import contextlib
import importlib.util
import io
import runpy
import sys
import tempfile
import tkinter as tk
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from PIL import Image, ImageDraw


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"스크립트를 불러올 수 없습니다: {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dataset_collector = load_script("dataset_collector", "01.이미지_수집.py")
label_custom = load_script("label_custom", "02.이미지_라벨링.py")
face_crop = load_script("face_crop_for_pipeline", "02-2.얼굴크롭.py")
train_custom = load_script("train_custom", "03.커스텀_모델_학습.py")


class FixedRandom:
    def shuffle(self, values):
        pass

    def random(self):
        return 0.1

    def uniform(self, low, high):
        return 1.0


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dataset = Path(self.temp.name) / "custom_dataset"
        self.classes = {0: "pencil"}
        self.dataset.mkdir()
        self.config = self.dataset / "data.yaml"
        self.config.write_text(yaml.safe_dump({
            "path": str(self.dataset),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": self.classes,
        }), encoding="utf-8")
        for split in ("train", "val", "test"):
            (self.dataset / "images" / split).mkdir(parents=True)
            (self.dataset / "labels" / split).mkdir(parents=True)
        image = Image.new("RGB", (100, 40), "blue")
        ImageDraw.Draw(image).rectangle((0, 0, 49, 39), fill="red")
        image.save(self.dataset / "images" / "train" / "positive.jpg")
        image.save(self.dataset / "images" / "train" / "negative.jpg")
        label_custom.save_labels(
            self.dataset / "labels" / "train" / "positive.txt", [(0, 0.25, 0.5, 0.3, 0.5)]
        )
        (self.dataset / "labels" / "train" / "negative.txt").write_text("", encoding="utf-8")
        for split in ("val", "test"):
            image.save(self.dataset / "images" / split / "sample.jpg")
            label_custom.save_labels(
                self.dataset / "labels" / split / "sample.txt", [(0, 0.25, 0.5, 0.3, 0.5)]
            )

    def test_flip_updates_labels_and_excludes_negatives_and_other_splits(self):
        sources = label_custom.augmentation_sources(self.dataset, self.classes)
        self.assertEqual([source.name for source, _ in sources], ["positive.jpg"])
        with patch.object(label_custom.random, "Random", return_value=FixedRandom()):
            self.assertEqual(label_custom.augment_dataset(self.dataset, sources, 2), 2)

        images = sorted((self.dataset / "images" / "train").glob("aug_*.jpg"))
        self.assertEqual(len(images), 2)
        for image in images:
            label = self.dataset / "labels" / "train" / f"{image.stem}.txt"
            self.assertEqual(label_custom.load_labels(label, self.classes), [(0, 0.75, 0.5, 0.3, 0.5)])
            with Image.open(image) as result:
                self.assertGreater(result.getpixel((10, 20))[2], result.getpixel((10, 20))[0])
        self.assertEqual(len(label_custom.augmentation_sources(self.dataset, self.classes)), 1)
        for split in ("val", "test"):
            self.assertEqual(len(list((self.dataset / "images" / split).iterdir())), 1)
            self.assertEqual(len(list((self.dataset / "labels" / split).iterdir())), 1)
        with patch.object(train_custom, "DATASET_DIR", self.dataset), patch.object(train_custom, "CONFIG_PATH", self.config):
            train_custom.check_dataset()

    def test_gui_supports_multiplier_and_additional_count(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        app = label_custom.LabelingApp(
            root, self.dataset, self.classes, label_custom.find_images(self.dataset)
        )
        app.augment_mode.current(1)
        app.augment_count.delete(0, tk.END)
        app.augment_count.insert(0, "3")
        with patch.object(label_custom.messagebox, "askyesno", return_value=True), \
             patch.object(label_custom.messagebox, "showinfo"), \
             patch.object(label_custom.random, "Random", return_value=FixedRandom()):
            app.augment()
            self.assertEqual(len(list((self.dataset / "images" / "train").glob("aug_*.jpg"))), 2)
            app.augment_mode.current(0)
            app.augment_count.delete(0, tk.END)
            app.augment_count.insert(0, "3")
            app.augment()
        self.assertEqual(len(list((self.dataset / "images" / "train").glob("aug_*.jpg"))), 5)

    def test_auto_suggestions_are_reviewed_before_saving(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        Image.new("RGB", (100, 40)).save(self.dataset / "images" / "train" / "new.jpg")
        class Detector:
            def __init__(self):
                self.calls = 0

            def suggest(self, image, existing):
                self.calls += 1
                return [(0, 0.25, 0.5, 0.2, 0.4), (0, 0.75, 0.5, 0.2, 0.4)]

        detector = Detector()
        app = label_custom.LabelingApp(
            root, self.dataset, self.classes, label_custom.find_images(self.dataset), detector
        )
        new_label = self.dataset / "labels" / "train" / "new.txt"
        self.assertEqual(app.images[app.index][1].stem, "new")
        self.assertEqual(detector.calls, 1)
        self.assertEqual(app.suggested_indices, {0, 1})
        self.assertFalse(new_label.exists())
        with patch.object(label_custom.messagebox, "showwarning") as warning:
            app.augment()
        warning.assert_called_once()
        self.assertFalse(list((self.dataset / "images" / "train").glob("aug_*.jpg")))
        texts = [
            app.canvas.itemcget(item, "text")
            for item in app.canvas.find_all()
            if app.canvas.type(item) == "text"
        ]
        self.assertEqual(texts, ["1. 0: pencil", "2. 0: pencil"])
        self.assertEqual(app.box_list.get(0, tk.END), ("1. 0: pencil [자동]", "2. 0: pencil [자동]"))
        app.box_list.selection_set(0)
        app.delete_box()
        texts = [
            app.canvas.itemcget(item, "text")
            for item in app.canvas.find_all()
            if app.canvas.type(item) == "text"
        ]
        self.assertEqual(texts, ["1. 0: pencil"])
        self.assertEqual(app.box_list.get(0, tk.END), ("1. 0: pencil [자동]",))
        self.assertEqual(app.suggested_indices, {0})
        self.assertTrue(app.save())
        self.assertEqual(label_custom.load_labels(new_label, self.classes), [(0, 0.75, 0.5, 0.2, 0.4)])
        self.assertTrue(app.show_image(app.index))
        self.assertEqual(detector.calls, 1)

    def test_collected_filename_selects_its_class(self):
        image = Image.new("RGB", (100, 40))
        with patch.object(dataset_collector, "DATASET_DIR", self.dataset), \
             patch.object(dataset_collector, "download_image", return_value=image), \
             patch.object(dataset_collector.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dataset_collector.save_images(["image"], 1, 1, None, 0), 1)

        collected = list((self.dataset / "images" / "train").glob("class_1_*.jpg"))
        self.assertEqual(len(collected), 1)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        app = label_custom.LabelingApp(root, self.dataset, {0: "pencil", 1: "pen"}, [("train", collected[0])])
        self.assertEqual(app.class_combo.current(), 1)

    def test_legacy_augmented_images_are_not_used_as_sources(self):
        image = self.dataset / "images" / "train" / "aug_positive_existing.jpg"
        Image.new("RGB", (100, 40)).save(image)
        label_custom.save_labels(self.dataset / "labels" / "train" / f"{image.stem}.txt", [(0, 0.5, 0.5, 0.2, 0.4)])
        sources = label_custom.augmentation_sources(self.dataset, self.classes)
        self.assertEqual([source.name for source, _ in sources], ["positive.jpg"])

    def test_delete_all_boxes_requires_confirmation_and_preserves_saved_label(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        image = self.dataset / "images" / "train" / "positive.jpg"
        app = label_custom.LabelingApp(root, self.dataset, self.classes, [("train", image)])
        app.boxes.append((0, 0.75, 0.5, 0.2, 0.4))
        app.suggested_indices.add(1)
        app.redraw()
        label = self.dataset / "labels" / "train" / "positive.txt"
        saved = label.read_text(encoding="utf-8")
        with patch.object(label_custom.messagebox, "askyesno", return_value=False):
            app.delete_all_boxes()
        self.assertEqual(len(app.boxes), 2)
        with patch.object(label_custom.messagebox, "askyesno", return_value=True):
            app.delete_all_boxes()
        self.assertEqual(app.boxes, [])
        self.assertEqual(app.suggested_indices, set())
        self.assertTrue(app.dirty)
        self.assertEqual(app.box_list.size(), 0)
        self.assertEqual(label.read_text(encoding="utf-8"), saved)

    def test_collection_skips_images_at_or_below_threshold_on_either_side(self):
        sizes = [(32, 80), (80, 31), (33, 33)]
        images = [Image.new("RGB", size) for size in sizes]
        with patch.object(dataset_collector, "DATASET_DIR", self.dataset), \
             patch.object(dataset_collector, "download_image", side_effect=images), \
             patch.object(dataset_collector.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            saved = dataset_collector.save_images(["a", "b", "c"], 0, 1, None, 32)
        self.assertEqual(saved, 1)
        collected = list((self.dataset / "images" / "train").glob("class_0_*.jpg"))
        self.assertEqual(len(collected), 1)
        with Image.open(collected[0]) as image:
            self.assertEqual(image.size, (33, 33))

    def test_collection_prompts_for_size_before_downloading(self):
        driver = Mock()
        with patch.object(dataset_collector, "prepare_dataset"), \
             patch.object(dataset_collector, "CONFIG_PATH", self.config), \
             patch.object(dataset_collector, "register_class", return_value=0), \
             patch.object(dataset_collector, "create_driver", return_value=driver), \
             patch.object(dataset_collector, "collect_image_urls", return_value=["image"]), \
             patch.object(dataset_collector, "save_images", return_value=1) as save, \
             patch("builtins.input", side_effect=["1", "pencil", "1", "48", "", "pencil"]), \
             contextlib.redirect_stdout(io.StringIO()):
            dataset_collector.main()
        self.assertEqual(save.call_args.args[-1], 48)
        driver.quit.assert_called_once()

    def test_collection_reuses_id_and_rejects_conflicts_or_gaps(self):
        with patch.object(dataset_collector, "CONFIG_PATH", self.config):
            self.assertEqual(dataset_collector.register_class("pencil", 0), 0)
            self.assertEqual(dataset_collector.register_class("pen", 1), 1)
            before = self.config.read_text(encoding="utf-8")
            for name, class_id in (("other", 0), ("pencil", 2), ("other", 3)):
                with self.assertRaises(ValueError):
                    dataset_collector.register_class(name, class_id)
                self.assertEqual(self.config.read_text(encoding="utf-8"), before)
            config = yaml.safe_load(before)
            config["names"] = ["pencil", "pen"]
            self.config.write_text(yaml.safe_dump(config), encoding="utf-8")
            self.assertEqual(dataset_collector.register_class("pen", 1), 1)
            self.assertEqual(dataset_collector.register_class("eraser", 2), 2)

    def test_collection_main_reuses_existing_class_with_different_keyword(self):
        image = Image.new("RGB", (50, 50))
        existing_label = self.dataset / "labels" / "train" / "positive.txt"
        before = existing_label.read_text(encoding="utf-8")
        driver = Mock()
        with patch.object(dataset_collector, "DATASET_DIR", self.dataset), \
             patch.object(dataset_collector, "CONFIG_PATH", self.config), \
             patch.object(dataset_collector, "create_driver", return_value=driver), \
             patch.object(dataset_collector, "collect_image_urls", return_value=["image"]), \
             patch.object(dataset_collector, "download_image", return_value=image), \
             patch.object(dataset_collector.time, "sleep"), \
             patch("builtins.input", side_effect=["1", "other keyword", "1", "0", "0"]), \
             contextlib.redirect_stdout(io.StringIO()):
            dataset_collector.main()
        collected = [
            path for split in ("train", "val", "test")
            for path in (self.dataset / "images" / split).glob("class_0_*.jpg")
        ]
        self.assertEqual(len(collected), 1)
        self.assertEqual(existing_label.read_text(encoding="utf-8"), before)
        self.assertEqual(yaml.safe_load(self.config.read_text(encoding="utf-8"))["names"], {0: "pencil"})
        driver.quit.assert_called_once()

    def test_label_shortcuts_and_multiple_box_deletion(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        image = self.dataset / "images" / "train" / "positive.jpg"
        app = label_custom.LabelingApp(root, self.dataset, self.classes, [("train", image)])
        app.boxes = [(0, x, 0.5, 0.1, 0.1) for x in (0.1, 0.3, 0.5, 0.7)]
        app.suggested_indices = {0, 2, 3}
        app.redraw()
        root.update()
        app.box_list.focus_force()
        app.box_list.selection_set(0)
        app.box_list.selection_set(2)
        root.update()
        app.box_list.event_generate("<Control-d>")
        root.update()
        self.assertEqual([box[1] for box in app.boxes], [0.3, 0.7])
        self.assertEqual(app.suggested_indices, {1})
        app.box_list.event_generate("<Control-a>")
        root.update()
        self.assertEqual(app.box_list.curselection(), (0, 1))
        with patch.object(label_custom.messagebox, "askyesno", return_value=True):
            app.box_list.event_generate("<Control-Shift-D>")
            root.update()
        self.assertEqual(app.boxes, [])
        app.boxes = [(0, 0.5, 0.5, 0.2, 0.2)]
        app.dirty = True
        app.augment_count.focus_force()
        root.update()
        app.augment_count.event_generate("<space>")
        root.update()
        self.assertTrue(app.dirty)
        app.augment_count.event_generate("<Control-s>")
        root.update()
        self.assertFalse(app.dirty)
        app.dirty = True
        app.box_list.focus_force()
        root.update()
        with patch.object(label_custom.messagebox, "showinfo") as info:
            app.box_list.event_generate("<space>")
            root.update()
        self.assertFalse(app.dirty)
        info.assert_called_once()

    def test_face_crop_filter_and_selection_preserve_other_classes(self):
        for split, name in (("train", "class_0_a.jpg"), ("train", "class_1_b.jpg"),
                            ("val", "class_1_c.jpg"), ("test", "class_10_d.jpg")):
            image = self.dataset / "images" / split / name
            Image.new("RGB", (40, 40)).save(image)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, self.dataset / "crops")
        app.class_filter.set("1")
        app.filter_images()
        root.update()
        self.assertEqual(len(app.visible), 2)
        app.select_visible()
        root.update()
        self.assertEqual({face_crop.image_class_id(app.images[i][1]) for i in app.checked}, {1})
        app.class_filter.set("10")
        app.filter_images()
        root.update()
        app.all_check.invoke()
        root.update()
        self.assertEqual(len(app.checked), 3)
        app.search_var.set("missing")
        root.update()
        self.assertEqual(len(app.visible), 0)
        self.assertEqual(len(app.checked), 3)
        app.search_var.set("")
        app.class_filter.set("1")
        app.filter_images()
        root.update()
        app.all_check.invoke()
        root.update()
        self.assertEqual({face_crop.image_class_id(app.images[i][1]) for i in app.checked}, {10})

    def test_face_crop_mouse_shift_and_control_select_rows(self):
        for name in ("class_0_a.jpg", "class_0_b.jpg", "class_0_c.jpg", "class_0_d.jpg"):
            Image.new("RGB", (40, 40)).save(self.dataset / "images" / "train" / name)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, self.dataset / "crops")
        app.class_filter.set("0")
        app.filter_images()
        root.update()

        def click(index, state=0):
            x, y, width, height = app.tree.bbox(str(app.visible[index]), "name")
            app.tree.event_generate("<ButtonPress-1>", x=x + 5, y=y + height // 2, state=state)
            app.tree.event_generate("<ButtonRelease-1>", x=x + 5, y=y + height // 2, state=state)
            root.update()

        click(0)
        click(2, 0x0001)
        self.assertEqual(app.checked, set(app.visible[:3]))
        click(3, 0x0004)
        self.assertEqual(app.checked, set(app.visible))
        click(1, 0x0004)
        self.assertEqual(app.checked, set(app.visible) - {app.visible[1]})

    def test_review_shortcuts_move_delete_and_continue_without_dialogs(self):
        output = self.dataset / "crops"
        image_dir = output / "images" / "train"
        image_dir.mkdir(parents=True)
        for name in ("class_1_other.jpg", "class_2_a.jpg", "class_2_b.jpg", "class_2_c.jpg"):
            Image.new("RGB", (50, 50)).save(image_dir / name)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, output)
        app.review_view.invoke()
        root.update()
        app.class_filter.focus_force()
        app.class_filter.set("2")
        app.class_filter.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual([app.images[i][1].name for i in app.checked], ["class_2_a.jpg"])
        with patch.object(face_crop.messagebox, "askyesno") as confirm, \
             patch.object(face_crop.messagebox, "showinfo") as info, \
             patch.object(face_crop.messagebox, "showwarning") as warning:
            app.move_button.focus_force()
            root.update()
            app.move_button.event_generate("<space>")
            while app.running:
                root.update()
            root.update()
            self.assertFalse((image_dir / "class_2_a.jpg").exists())
            self.assertEqual(len(list((self.dataset / "images" / "train").glob("class_2_a_crop_*.jpg"))), 1)
            self.assertEqual([app.images[i][1].name for i in app.checked], ["class_2_b.jpg"])
            app.delete_button.focus_force()
            root.update()
            app.delete_button.event_generate("<Control-d>")
            while app.running:
                root.update()
            root.update()
            self.assertFalse((image_dir / "class_2_b.jpg").exists())
            self.assertEqual([app.images[i][1].name for i in app.checked], ["class_2_c.jpg"])
            self.assertTrue((image_dir / "class_1_other.jpg").exists())
            confirm.assert_not_called()
            info.assert_not_called()
            warning.assert_not_called()
            app.search_entry.focus_force()
            root.update()
            app.search_entry.event_generate("<space>")
            root.update()
            self.assertEqual(app.search_var.get(), " ")
            self.assertTrue((image_dir / "class_2_c.jpg").exists())
            app.search_entry.event_generate("<Control-d>")
            root.update()
            self.assertTrue((image_dir / "class_2_c.jpg").exists())
            app.search_var.set("")
            app.class_filter.event_generate("<<ComboboxSelected>>")
            root.update()
            app.tree.event_generate("<Control-d>")
            while app.running:
                root.update()
            root.update()
            self.assertFalse((image_dir / "class_2_c.jpg").exists())
            self.assertEqual(app.class_filter.get(), "2")
            self.assertFalse(app.checked)
            app.tree.event_generate("<space>")
            root.update()
            self.assertTrue((image_dir / "class_1_other.jpg").exists())

    def test_review_selects_first_after_batch_and_releases_auto_selection_on_filter(self):
        output = self.dataset / "crops"
        image_dir = output / "images" / "train"
        image_dir.mkdir(parents=True)
        for name in ("class_1_other.jpg", "class_2_a.jpg", "class_2_b.jpg", "class_2_c.jpg"):
            Image.new("RGB", (50, 50)).save(image_dir / name)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, output)
        app.review_view.invoke()
        root.update()
        self.assertEqual([app.images[i][1].name for i in app.checked], ["class_1_other.jpg"])
        app.class_filter.set("1")
        app.class_filter.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual([app.images[i][1].name for i in app.checked], ["class_1_other.jpg"])
        app.class_filter.set("2")
        app.class_filter.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertEqual([app.images[i][1].name for i in app.checked], ["class_2_a.jpg"])
        third = app.visible[2]
        app.tree.selection_set(str(third))
        app.tree.focus(str(third))
        app.selection_changed()
        root.update()
        app.review_action("move")
        while app.running:
            root.update()
        root.update()
        self.assertFalse((image_dir / "class_2_c.jpg").exists())
        self.assertTrue((image_dir / "class_1_other.jpg").exists())
        self.assertEqual([app.images[i][1].name for i in app.checked], ["class_2_a.jpg"])
        self.assertEqual(app.tree.focus(), str(app.visible[0]))

    def test_review_delete_shortcut_after_checkbox_click_and_on_class_filter(self):
        output = self.dataset / "crops"
        image_dir = output / "images" / "train"
        image_dir.mkdir(parents=True)
        for name in ("class_0_a.jpg", "class_0_b.jpg"):
            Image.new("RGB", (50, 50)).save(image_dir / name)
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, output)
        app.review_view.invoke()
        root.update()
        app.search_entry.focus_force()
        root.update()
        row = str(app.visible[0])
        x, y, width, height = app.tree.bbox(row, "check")
        for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            app.tree.event_generate(event, x=x + width // 2, y=y + height // 2)
        root.update()
        self.assertIs(root.focus_get(), app.tree)
        app.tree.event_generate("<ButtonPress-1>", x=x + width // 2, y=y + height // 2)
        app.tree.event_generate("<ButtonRelease-1>", x=x + width // 2, y=y + height // 2)
        root.update()
        root.focus_get().event_generate("<Control-d>")
        root.update()
        while app.running:
            root.update()
        self.assertFalse((image_dir / "class_0_a.jpg").exists())

        app.class_filter.focus_force()
        root.update()
        root.focus_get().event_generate("<Control-d>")
        root.update()
        while app.running:
            root.update()
        self.assertFalse((image_dir / "class_0_b.jpg").exists())

    def test_move_crop_keeps_original_label_and_split(self):
        output = self.dataset / "crops"
        crop = output / "images" / "val" / "class_0_a.jpg"
        crop.parent.mkdir(parents=True)
        Image.new("RGB", (45, 50), "red").save(crop)
        original = self.dataset / "images" / "val" / crop.name
        Image.new("RGB", (80, 80), "blue").save(original)
        label = self.dataset / "labels" / "val" / f"{crop.stem}.txt"
        label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        original_bytes, crop_bytes = original.read_bytes(), crop.read_bytes()

        target = face_crop.move_crop(self.dataset, output, "val", crop)
        self.assertEqual(target.parent, original.parent)
        self.assertEqual(face_crop.image_class_id(target), 0)
        self.assertEqual(target.read_bytes(), crop_bytes)
        self.assertFalse(crop.exists())
        self.assertEqual(original.read_bytes(), original_bytes)
        self.assertEqual(label.read_text(encoding="utf-8"), "0 0.5 0.5 0.4 0.4\n")
        self.assertFalse((label.parent / f"{target.stem}.txt").exists())

    def test_move_crop_failure_and_collision_preserve_files(self):
        output = self.dataset / "crops"
        crop = output / "images" / "train" / "class_0_[a].jpg"
        crop.parent.mkdir(parents=True)
        Image.new("RGB", (50, 50)).save(crop)
        original = crop.read_bytes()
        identifier = types.SimpleNamespace(hex="fixed")
        conflict = self.dataset / "images" / "train" / "class_0_[a]_crop_fixed.png"
        conflict.write_bytes(b"existing")
        with patch.object(face_crop.uuid, "uuid4", return_value=identifier):
            with self.assertRaises(FileExistsError):
                face_crop.move_crop(self.dataset, output, "train", crop)
            self.assertEqual(conflict.read_bytes(), b"existing")
            conflict.unlink()
            with patch.object(face_crop.shutil, "copyfileobj", side_effect=OSError("copy failed")):
                with self.assertRaises(OSError):
                    face_crop.move_crop(self.dataset, output, "train", crop)
            self.assertFalse((conflict.parent / "class_0_[a]_crop_fixed.jpg").exists())
            unlink = Path.unlink

            def fail_source_unlink(path, *args, **kwargs):
                if path == crop:
                    raise PermissionError("locked")
                return unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_source_unlink):
                with self.assertRaises(PermissionError):
                    face_crop.move_crop(self.dataset, output, "train", crop)
            self.assertFalse((conflict.parent / "class_0_[a]_crop_fixed.jpg").exists())
        self.assertEqual(crop.read_bytes(), original)

    def test_review_selected_crops_move_delete_and_keep_failures_selected(self):
        output = self.dataset / "crops"
        crops = []
        for split, name in (("train", "class_0_a.jpg"), ("val", "class_0_b.jpg"),
                            ("test", "class_1_c.jpg")):
            path = output / "images" / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (50, 50)).save(path)
            crops.append((split, path))
        protected_label = output / "labels" / "val" / "class_0_b.txt"
        protected_label.parent.mkdir(parents=True)
        protected_label.write_text("protected", encoding="utf-8")
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, output)
        app.review_view.invoke()
        root.update()
        self.assertEqual(app.view_mode.get(), "review")
        self.assertEqual(set(app.images), set(crops))
        app.tree.selection_set([str(app.images.index(item)) for item in crops[:2]])
        app.selection_changed()
        root.update()
        with patch.object(face_crop.messagebox, "askyesno") as confirm, \
             patch.object(face_crop.messagebox, "showwarning") as warning, \
             patch.object(face_crop.messagebox, "showinfo") as info:
            app.review_action("move")
            self.assertEqual(str(app.review_view["state"]), "disabled")
            while app.running:
                root.update()
            confirm.assert_not_called()
            warning.assert_not_called()
            info.assert_not_called()
        self.assertIn("오류 1개", app.status.get())
        self.assertIn("크롭에 연결된 라벨", app.log.get("1.0", "end"))
        self.assertFalse(crops[0][1].exists())
        self.assertTrue(crops[1][1].exists())
        self.assertTrue(crops[2][1].exists())
        self.assertEqual({app.images[index] for index in app.checked}, {crops[1]})
        moved = list((self.dataset / "images" / "train").glob("class_0_a_crop_*.jpg"))
        self.assertEqual(len(moved), 1)
        self.assertTrue(protected_label.exists())
        with patch.object(face_crop.messagebox, "askyesno") as confirm, \
             patch.object(face_crop.messagebox, "showwarning") as warning:
            app.review_action("delete")
            while app.running:
                root.update()
            confirm.assert_not_called()
            warning.assert_not_called()
        self.assertTrue(crops[1][1].exists())
        self.assertTrue(protected_label.exists())
        self.assertEqual({app.images[index] for index in app.checked}, {crops[1]})
        protected_label.unlink()
        with patch.object(face_crop.messagebox, "askyesno") as confirm, \
             patch.object(face_crop.messagebox, "showinfo") as info:
            app.review_action("delete")
            while app.running:
                root.update()
            confirm.assert_not_called()
            info.assert_not_called()
        self.assertFalse(crops[1][1].exists())
        self.assertTrue(crops[2][1].exists())
        self.assertTrue(moved[0].exists())
        app.source_view.invoke()
        root.update()
        self.assertFalse(app.checked)
        self.assertIn(("train", moved[0]), app.images)

    def test_small_images_and_existing_labels_are_excluded_together(self):
        for split, size in (("train", (32, 80)), ("val", (80, 32)), ("test", (33, 33))):
            Image.new("RGB", size).save(self.dataset / "images" / split / "small.jpg")
        label = self.dataset / "labels" / "train" / "small.txt"
        label.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
        images = label_custom.find_images(self.dataset)
        small = label_custom.find_small_images(images, 32)
        self.assertEqual({(split, path.name) for split, path in small},
                         {("train", "small.jpg"), ("val", "small.jpg")})

        label_custom.exclude_small_images(self.dataset, small)
        self.assertFalse((self.dataset / "images" / "train" / "small.jpg").exists())
        self.assertFalse(label.exists())
        self.assertEqual(
            (self.dataset / "excluded" / "labels" / "train" / "small.txt").read_text(encoding="utf-8"),
            "0 0.5 0.5 0.2 0.4\n",
        )
        self.assertTrue((self.dataset / "excluded" / "images" / "val" / "small.jpg").is_file())
        self.assertFalse((self.dataset / "excluded" / "labels" / "val" / "small.txt").exists())
        self.assertTrue((self.dataset / "images" / "test" / "small.jpg").is_file())

    def test_exclusion_conflict_never_overwrites_existing_data(self):
        image = self.dataset / "images" / "train" / "positive.jpg"
        target = self.dataset / "excluded" / "images" / "train" / image.name
        target.parent.mkdir(parents=True)
        target.write_bytes(b"existing")
        with self.assertRaises((FileExistsError, ValueError)):
            label_custom.exclude_small_images(self.dataset, [("train", image)])
        self.assertTrue(image.is_file())
        self.assertTrue((self.dataset / "labels" / "train" / "positive.txt").is_file())
        self.assertEqual(target.read_bytes(), b"existing")

    def test_exclusion_rolls_back_if_label_move_fails(self):
        image = self.dataset / "images" / "train" / "positive.jpg"
        label = self.dataset / "labels" / "train" / "positive.txt"
        original_rename = Path.rename

        def rename(source, target):
            if source == label:
                raise PermissionError("label is locked")
            return original_rename(source, target)

        with patch.object(Path, "rename", rename), self.assertRaises(PermissionError):
            label_custom.exclude_small_images(self.dataset, [("train", image)])
        self.assertTrue(image.is_file())
        self.assertTrue(label.is_file())
        self.assertFalse((self.dataset / "excluded" / "images" / "train" / image.name).exists())

    def test_startup_cancellation_preserves_images_and_labels(self):
        root = Mock()
        with patch.object(label_custom.tk, "Tk", return_value=root), \
             patch.object(label_custom, "DATASET_DIR", self.dataset), \
             patch.object(label_custom, "CONFIG_PATH", self.config), \
             patch.object(label_custom.simpledialog, "askinteger", return_value=40), \
             patch.object(label_custom.messagebox, "askyesno", return_value=False), \
             patch.object(label_custom, "LabelingApp") as app:
            label_custom.main()
        app.assert_not_called()
        root.destroy.assert_called_once()
        self.assertTrue((self.dataset / "images" / "train" / "positive.jpg").is_file())
        self.assertTrue((self.dataset / "labels" / "train" / "positive.txt").is_file())

    def test_startup_moves_small_images_before_opening_labeler(self):
        large = self.dataset / "images" / "train" / "large.jpg"
        Image.new("RGB", (100, 50)).save(large)
        root = Mock()
        with patch.object(label_custom.tk, "Tk", return_value=root), \
             patch.object(label_custom, "DATASET_DIR", self.dataset), \
             patch.object(label_custom, "CONFIG_PATH", self.config), \
             patch.object(label_custom.simpledialog, "askinteger", return_value=40), \
             patch.object(label_custom.messagebox, "askyesno", return_value=True), \
             patch.object(label_custom, "load_auto_labeler", return_value=(None, "")), \
             patch.object(label_custom, "LabelingApp", return_value=Mock(photo=object())) as app:
            label_custom.main()
        self.assertEqual(app.call_args.args[3], [("train", large)])
        self.assertTrue((self.dataset / "excluded" / "labels" / "train" / "positive.txt").is_file())
        root.deiconify.assert_called_once()


class AutomaticLabelingTests(unittest.TestCase):
    def test_warns_when_no_model_supports_a_registered_class(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "yolo26n.pt").touch()
            fake = types.SimpleNamespace(YOLO=lambda path: types.SimpleNamespace(names={0: "person"}))
            with patch.object(label_custom, "BASE_DIR", root), patch.dict(sys.modules, {"ultralytics": fake}):
                detector, warning = label_custom.load_auto_labeler({0: "pencil"})
            self.assertIsNotNone(detector)
            self.assertIn("pencil", warning)
            self.assertIn("yolo-custom.pt", warning)

    def test_class_mapping_clipping_and_duplicate_suppression(self):
        class Tensor:
            def __init__(self, value):
                self.value = value

            def cpu(self):
                return self

            def tolist(self):
                return self.value

        class Model:
            def __init__(self, names, boxes, ids, scores):
                self.names = names
                self.boxes = types.SimpleNamespace(xywhn=Tensor(boxes), cls=Tensor(ids), conf=Tensor(scores))
                self.calls = []

            def predict(self, **kwargs):
                self.calls.append(kwargs)
                return [types.SimpleNamespace(boxes=self.boxes)]

        base = Model({0: "person", 1: "PENCIL", 2: "car"}, [
            [0.25, 0.5, 0.2, 0.4], [0.5, 0.5, 0.3, 0.4]
        ], [1, 2], [0.8, 0.9])
        custom = Model({0: "pencil"}, [
            [0.25, 0.5, 0.2, 0.4], [0.98, 0.5, 0.1, 0.2]
        ], [0, 0], [0.9, 0.7])
        detector = label_custom.AutoLabeler([base, custom], {0: "pencil", 1: "person"})
        boxes = detector.suggest("frame")
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0][0], 0)
        self.assertAlmostEqual(boxes[1][1] + boxes[1][3] / 2, 1.0)
        self.assertEqual(set(base.calls[0]["classes"]), {0, 1})
        self.assertEqual(custom.calls[0]["classes"], [0])
        self.assertEqual(detector.suggest("frame", boxes), [])


class IncrementalTrainingTests(unittest.TestCase):
    def test_only_yolo26_custom_weights_continue_and_class_ids_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            output = base / "yolo-custom.pt"
            output.touch()
            calls = []

            class Model:
                def __init__(self, path):
                    calls.append(path)
                    architecture = "yolo26n.yaml" if len(calls) == 1 else "yolo11n.yaml"
                    self.model = types.SimpleNamespace(yaml={"yaml_file": architecture})
                    self.names = {0: "pencil"}

            with patch.object(train_custom, "OUTPUT_MODEL_PATH", output), patch.object(train_custom, "BASE_DIR", base):
                with contextlib.redirect_stdout(io.StringIO()):
                    current = train_custom.select_training_model(Model, {0: "pencil", 1: "pen"})
                self.assertEqual(current.names, {0: "pencil"})
                self.assertEqual(len(calls), 1)
                calls.clear()
                with self.assertRaises(ValueError):
                    train_custom.select_training_model(Model, {0: "pen"})
                calls.clear()

                def old_model(path):
                    calls.append(path)
                    return types.SimpleNamespace(model=types.SimpleNamespace(yaml={"yaml_file": "yolo11n.yaml"}))

                with contextlib.redirect_stdout(io.StringIO()):
                    train_custom.select_training_model(old_model, {0: "pencil"})
                self.assertEqual(calls, [str(output), str(base / "yolo26n.pt")])


class WebcamTests(unittest.TestCase):
    def test_base_and_custom_models_use_original_frame_and_overlay_both(self):
        class Camera:
            released = False

            def isOpened(self):
                return True

            def read(self):
                return True, "original"

            def release(self):
                self.released = True

        class Result:
            def __init__(self, name):
                self.names = {0: name}

            def plot(self, img=None):
                plots.append((dict(self.names), img))
                return "base drawn" if img is None else "both drawn"

        class Model:
            def __init__(self, path):
                self.path = path
                loaded.append(path)

            def predict(self, **kwargs):
                predictions.append(kwargs)
                return [Result("person" if self.path.endswith("yolo26n.pt") else "pencil")]

        camera = Camera()
        plots, loaded, predictions, shown, closed = [], [], [], [], []
        cv2 = types.SimpleNamespace(
            VideoCapture=lambda index: camera,
            imshow=lambda title, frame: shown.append(frame),
            waitKey=lambda delay: ord("q"),
            destroyAllWindows=lambda: closed.append(True),
        )
        with tempfile.TemporaryDirectory() as temp:
            custom = Path(temp) / "yolo-custom.pt"
            custom.touch()
            with patch.dict(sys.modules, {"cv2": cv2, "ultralytics": types.SimpleNamespace(YOLO=Model)}):
                code = runpy.run_path(str(Path(__file__).with_name("04.웹캠_객체_탐지.py")))
                code["main"].__globals__["MODEL_PATH"] = custom
                with contextlib.redirect_stdout(io.StringIO()):
                    code["main"]()
        self.assertTrue(loaded[0].endswith("yolo26n.pt"))
        self.assertEqual([call["source"] for call in predictions], ["original", "original"])
        self.assertEqual(plots, [({0: "base:person"}, None), ({0: "custom:pencil"}, "base drawn")])
        self.assertEqual(shown, ["both drawn"])
        self.assertTrue(camera.released)
        self.assertTrue(closed)


if __name__ == "__main__":
    unittest.main()
