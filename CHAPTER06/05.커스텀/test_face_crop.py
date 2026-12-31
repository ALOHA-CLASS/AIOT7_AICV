import importlib.util
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw


spec = importlib.util.spec_from_file_location("face_crop", Path(__file__).with_name("02-2.얼굴크롭.py"))
face_crop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(face_crop)


class Detector:
    def __init__(self, faces):
        self.faces = faces

    def detectMultiScale(self, image, **kwargs):
        return self.faces


class FaceCropTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.dataset = self.base / "데이터"
        self.output = self.base / "결과"
        self.source = self.dataset / "images" / "train" / "인물.png"
        self.source.parent.mkdir(parents=True)
        image = Image.new("RGB", (200, 150), "blue")
        ImageDraw.Draw(image).rectangle((50, 20, 149, 99), fill="red")
        image.save(self.source)

    def test_selects_largest_face_and_limits_longest_side_without_enlarging(self):
        with Image.open(self.source) as image:
            face = face_crop.crop_face(image, Detector([(0, 0, 20, 20), (50, 20, 100, 80)]), 50)
        self.assertEqual(face.size, (50, 40))
        self.assertEqual(face.getpixel((25, 20)), (255, 0, 0))
        with Image.open(self.source) as image:
            face = face_crop.crop_face(image, Detector([(50, 20, 100, 80)]), 500)
        self.assertEqual(face.size, (100, 80))

    def test_copy_preserves_source_and_split_and_never_replaces_existing_file(self):
        before = self.source.read_bytes()
        detector = Detector([(50, 20, 100, 80)])
        target = face_crop.save_crop(self.dataset, self.output, "train", self.source, detector, 50, False)
        self.assertEqual(target, self.output / "images" / "train" / self.source.name)
        self.assertEqual(self.source.read_bytes(), before)
        with Image.open(target) as image:
            self.assertEqual(image.size, (50, 40))
        saved = target.read_bytes()
        with self.assertRaises(FileExistsError):
            face_crop.save_crop(self.dataset, self.output, "train", self.source, detector, 10, False)
        self.assertEqual(target.read_bytes(), saved)

    def test_overwrite_protects_labels_and_missing_face_leaves_source_untouched(self):
        before = self.source.read_bytes()
        label = self.dataset / "labels" / "train" / "인물.txt"
        label.parent.mkdir(parents=True)
        label.write_text("0 0.5 0.5 0.5 0.5", encoding="utf-8")
        with self.assertRaises(ValueError):
            face_crop.save_crop(self.dataset, self.output, "train", self.source, Detector([(0, 0, 30, 30)]), 50, True)
        self.assertEqual(self.source.read_bytes(), before)
        label.unlink()
        result = face_crop.save_crop(self.dataset, self.output, "train", self.source, Detector([]), 50, True)
        self.assertIsNone(result)
        self.assertEqual(self.source.read_bytes(), before)
        face_crop.save_crop(self.dataset, self.output, "train", self.source, Detector([(50, 20, 100, 80)]), 50, True)
        with Image.open(self.source) as image:
            self.assertEqual(image.size, (50, 40))

    def test_failed_overwrite_keeps_original(self):
        before = self.source.read_bytes()
        with patch.object(face_crop.os, "replace", side_effect=OSError("쓰기 실패")):
            with self.assertRaises(OSError):
                face_crop.save_crop(self.dataset, self.output, "train", self.source, Detector([(0, 0, 50, 50)]), 50, True)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_real_detector_crops_sample_image(self):
        sample = face_crop.BASE_DIR.parent.parent / "images" / "people.png"
        with Image.open(sample) as image:
            face = face_crop.crop_face(image, face_crop.create_detector(), 128)
        self.assertIsNotNone(face)
        self.assertLessEqual(max(face.size), 128)

    def test_select_all_and_process_selected_images(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        app = face_crop.FaceCropApp(root, self.dataset, self.output)
        app.all_check.invoke()
        self.assertEqual(app.checked, {0})
        app.max_size.set("40")
        with patch.object(face_crop, "create_detector", return_value=Detector([(50, 20, 100, 80)])), \
             patch.object(face_crop.messagebox, "showinfo"):
            app.start()
            while app.running:
                root.update()
        with Image.open(self.output / "images" / "train" / self.source.name) as image:
            self.assertEqual(image.size, (40, 32))
        app.all_check.invoke()
        self.assertEqual(app.checked, set())


if __name__ == "__main__":
    unittest.main()
