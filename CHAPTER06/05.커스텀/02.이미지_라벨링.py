import math
import os
import random
import tempfile
import tkinter as tk
import uuid
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

import yaml
from PIL import Image, ImageEnhance, ImageOps, ImageTk


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset"
CONFIG_PATH = DATASET_DIR / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
AUGMENTED_PREFIXES = ("증강_", "aug_")
COLORS = ("#ff4444", "#00cc66", "#3399ff", "#ffcc00", "#dd66ff")
AUTO_CONFIDENCE = 0.5
AUTO_IOU = 0.5


def load_classes(config_path):
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"데이터셋 설정이 올바르지 않습니다: {config_path}")

    names = config.get("names")
    if isinstance(names, list):
        classes = dict(enumerate(names))
    elif isinstance(names, dict):
        try:
            classes = {int(key): name for key, name in names.items()}
        except (TypeError, ValueError) as error:
            raise ValueError("클래스 ID는 정수여야 합니다.") from error
        if len(classes) != len(names):
            raise ValueError("중복된 클래스 ID가 있습니다.")
    else:
        classes = {}
    if not classes or set(classes) != set(range(len(classes))):
        raise ValueError("data.yaml에 0부터 연속된 클래스 ID를 등록하세요.")
    if not all(isinstance(name, str) and name.strip() for name in classes.values()):
        raise ValueError("클래스 이름은 비어 있지 않은 문자열이어야 합니다.")
    return dict(sorted(classes.items()))


def find_images(dataset_dir):
    images = []
    for split in SPLITS:
        image_dir = dataset_dir / "images" / split
        if not image_dir.is_dir():
            continue
        paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        stems = [path.stem.casefold() for path in paths]
        if len(stems) != len(set(stems)):
            raise ValueError(f"같은 이름의 이미지가 있어 라벨이 겹칩니다: {image_dir}")
        images.extend((split, path) for path in paths)
    if not images:
        raise ValueError(f"라벨링할 이미지가 없습니다: {dataset_dir / 'images'}")
    return images


def find_small_images(images, min_size):
    if min_size < 0:
        raise ValueError("이미지 크기는 0 이상의 정수여야 합니다.")
    if min_size == 0:
        return []
    small = []
    for split, image_path in images:
        try:
            with Image.open(image_path) as image:
                if min(image.size) <= min_size:
                    small.append((split, image_path))
        except (OSError, ValueError) as error:
            raise ValueError(f"이미지 크기를 확인할 수 없습니다: {image_path}\n{error}") from error
    return small


def exclude_small_images(dataset_dir, images):
    moves = []
    for split, image_path in images:
        label_path = dataset_dir / "labels" / split / f"{image_path.stem}.txt"
        image_target = dataset_dir / "excluded" / "images" / split / image_path.name
        label_target = dataset_dir / "excluded" / "labels" / split / label_path.name
        if image_target.exists() or label_target.exists():
            raise FileExistsError(f"제외 폴더에 같은 이름의 파일이 있습니다: {image_path.name}")
        moves.append((image_path, image_target))
        if label_path.exists():
            if not label_path.is_file():
                raise ValueError(f"라벨이 파일이 아닙니다: {label_path}")
            moves.append((label_path, label_target))

    completed = []
    try:
        for source, target in moves:
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            completed.append((source, target))
    except OSError as error:
        rollback_errors = []
        for source, target in reversed(completed):
            try:
                target.rename(source)
            except OSError as rollback_error:
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise OSError("이동 실패 후 일부 파일을 복원하지 못했습니다:\n" + "\n".join(rollback_errors)) from error
        raise


def load_labels(label_path, classes):
    if not label_path.exists():
        return []
    boxes = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        try:
            if len(values) != 5:
                raise ValueError("한 줄에 클래스 ID와 좌표 4개가 필요합니다.")
            class_id = int(values[0])
            x, y, width, height = (float(value) for value in values[1:])
            if class_id not in classes:
                raise ValueError("등록되지 않은 클래스 ID입니다.")
            if not all(0 <= value <= 1 for value in (x, y, width, height)) or width <= 0 or height <= 0:
                raise ValueError("박스 좌표 또는 크기가 올바르지 않습니다.")
        except ValueError as error:
            raise ValueError(f"라벨 오류 {label_path}:{line_number}: {error}") from error
        boxes.append((class_id, x, y, width, height))
    return boxes


def save_labels(label_path, boxes):
    label_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=label_path.parent, delete=False
        ) as file:
            temp_path = Path(file.name)
            for class_id, x, y, width, height in boxes:
                file.write(f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n")
        os.replace(temp_path, label_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def augmentation_sources(dataset_dir, classes):
    sources = []
    image_dir = dataset_dir / "images" / "train"
    if not image_dir.is_dir():
        return sources
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if image_path.stem.startswith(AUGMENTED_PREFIXES):
            continue
        label_path = dataset_dir / "labels" / "train" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        boxes = load_labels(label_path, classes)
        if boxes:
            sources.append((image_path, boxes))
    return sources


def augment_dataset(dataset_dir, sources, count, progress=None):
    if not sources or count <= 0:
        raise ValueError("증강할 원본 이미지와 양의 생성 개수가 필요합니다.")
    image_dir = dataset_dir / "images" / "train"
    label_dir = dataset_dir / "labels" / "train"
    label_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random()
    sources = list(sources)
    rng.shuffle(sources)

    for index in range(count):
        source, boxes = sources[index % len(sources)]
        with Image.open(source) as image:
            augmented = image.convert("RGB")
        flipped = rng.random() < 0.5
        if flipped:
            augmented = ImageOps.mirror(augmented)
        augmented = ImageEnhance.Brightness(augmented).enhance(rng.uniform(0.8, 1.2))
        augmented = ImageEnhance.Contrast(augmented).enhance(rng.uniform(0.8, 1.2))
        augmented = ImageEnhance.Color(augmented).enhance(rng.uniform(0.8, 1.2))

        stem = f"aug_{source.stem}_{uuid.uuid4().hex}"
        image_path = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"
        image_created = False
        label_created = False
        try:
            with image_path.open("xb") as file:
                image_created = True
                augmented.save(file, format="JPEG", quality=90)
            with label_path.open("x", encoding="utf-8") as file:
                label_created = True
                for class_id, x, y, width, height in boxes:
                    if flipped:
                        x = 1 - x
                    file.write(f"{class_id} {x:.6f} {y:.6f} {width:.6f} {height:.6f}\n")
        except (OSError, ValueError):
            if image_created:
                image_path.unlink()
            if label_created:
                label_path.unlink()
            raise
        if progress is not None:
            progress(index + 1, count)
    return count


def box_iou(first, second):
    _, x1, y1, w1, h1 = first
    _, x2, y2, w2, h2 = second
    overlap_w = max(0, min(x1 + w1 / 2, x2 + w2 / 2) - max(x1 - w1 / 2, x2 - w2 / 2))
    overlap_h = max(0, min(y1 + h1 / 2, y2 + h2 / 2) - max(y1 - h1 / 2, y2 - h2 / 2))
    intersection = overlap_w * overlap_h
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / union if union > 0 else 0


class AutoLabeler:
    def __init__(self, models, classes):
        self.models = models
        self.class_ids = {name.strip().casefold(): class_id for class_id, name in classes.items()}
        if len(self.class_ids) != len(classes):
            raise ValueError("자동 제안에는 서로 다른 클래스 이름이 필요합니다.")

    def suggest(self, image, existing=()):
        candidates = []
        for model in self.models:
            model_classes = {
                class_id: self.class_ids[name.strip().casefold()]
                for class_id, name in model.names.items()
                if name.strip().casefold() in self.class_ids
            }
            if not model_classes:
                continue
            result = model.predict(
                source=image, conf=AUTO_CONFIDENCE, classes=list(model_classes), verbose=False
            )[0]
            if result.boxes is None:
                continue
            coordinates = result.boxes.xywhn.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            predicted_classes = result.boxes.cls.cpu().tolist()
            for coords, score, model_class in zip(coordinates, scores, predicted_classes):
                class_id = model_classes.get(int(model_class))
                if class_id is None or not all(math.isfinite(value) for value in (*coords, score)):
                    continue
                x, y, width, height = coords
                left, top = max(0.0, x - width / 2), max(0.0, y - height / 2)
                right, bottom = min(1.0, x + width / 2), min(1.0, y + height / 2)
                if right <= left or bottom <= top:
                    continue
                box = (class_id, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
                candidates.append((score, box))

        selected = list(existing)
        additions = []
        for _, box in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
            if any(previous[0] == box[0] and box_iou(previous, box) >= AUTO_IOU for previous in selected):
                continue
            selected.append(box)
            additions.append(box)
        return additions


def load_auto_labeler(classes):
    paths = (BASE_DIR / "yolo26n.pt", BASE_DIR / "yolo-custom.pt")
    available = [path for path in paths if path.is_file()]
    missing = [path.name for path in paths if not path.is_file()]
    if not available:
        return None, "자동 제안 모델이 없습니다. 수동 라벨링은 사용할 수 있습니다."
    try:
        from ultralytics import YOLO
    except ImportError as error:
        return None, f"Ultralytics를 불러올 수 없어 자동 제안을 사용할 수 없습니다: {error}"

    models = []
    errors = []
    for path in available:
        try:
            models.append(YOLO(str(path)))
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
    if missing:
        errors.append("없는 모델: " + ", ".join(missing))
    if not models:
        return None, "\n".join(errors)
    supported = {
        name.strip().casefold() for model in models for name in model.names.values()
    }
    unsupported = [name for name in classes.values() if name.strip().casefold() not in supported]
    if unsupported:
        errors.append("모델에 없는 클래스는 수동으로 라벨링하세요: " + ", ".join(unsupported))
    return AutoLabeler(models, classes), "\n".join(errors)


class LabelingApp:
    def __init__(self, root, dataset_dir, classes, images, detector=None):
        self.root = root
        self.dataset_dir = dataset_dir
        self.classes = classes
        self.images = images
        self.detector = detector
        self.index = 0
        self.boxes = []
        self.suggested_indices = set()
        self.dirty = False
        self.start_point = None
        self.photo = None

        root.title("YOLO 이미지 라벨링")
        root.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        self.progress = ttk.Label(top)
        self.progress.pack(anchor="w")
        ttk.Label(top, text="클래스 선택 후 이미지에서 마우스로 객체를 드래그하세요.").pack(anchor="w")
        class_row = ttk.Frame(top)
        class_row.pack(fill="x", pady=(5, 0))
        ttk.Label(class_row, text="클래스:").pack(side="left")
        self.class_combo = ttk.Combobox(
            class_row, state="readonly",
            values=[f"{class_id}: {name}" for class_id, name in classes.items()],
            width=35,
        )
        self.class_combo.pack(side="left", padx=5)
        self.class_combo.current(0)

        augment_row = ttk.Frame(top)
        augment_row.pack(fill="x", pady=(5, 0))
        ttk.Label(augment_row, text="학습 이미지 증강:").pack(side="left")
        self.augment_mode = ttk.Combobox(
            augment_row, state="readonly", values=("추가 개수", "원본 기준 배수"), width=14
        )
        self.augment_mode.pack(side="left", padx=5)
        self.augment_mode.current(0)
        self.augment_count = ttk.Entry(augment_row, width=6)
        self.augment_count.insert(0, "1")
        self.augment_count.pack(side="left")
        ttk.Button(augment_row, text="증강 생성 (Ctrl+G)", command=self.augment).pack(side="left", padx=5)
        self.augment_status = ttk.Label(augment_row, text="train의 라벨 있는 원본만 사용")
        self.augment_status.pack(side="left", padx=5)

        self.suggestion_status = ttk.Label(top, text="자동 제안은 확인 후 저장하세요.")
        self.suggestion_status.pack(anchor="w", pady=(5, 0))

        content = ttk.Frame(root, padding=(8, 0))
        content.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(content, background="#333333", highlightthickness=0)
        self.canvas.pack(side="left", anchor="n")
        self.canvas.bind("<ButtonPress-1>", self.start_box)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", self.finish_box)

        side = ttk.Frame(content, padding=(8, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="박스 목록").pack(anchor="w")
        self.box_list = tk.Listbox(side, width=28, height=15, exportselection=False, selectmode=tk.EXTENDED)
        self.box_list.pack(fill="y", expand=True)
        ttk.Button(side, text="선택 박스 삭제 (Ctrl+D)", command=self.delete_box).pack(fill="x", pady=4)
        ttk.Button(side, text="전체 삭제 (Ctrl+Shift+D)", command=self.delete_all_boxes).pack(fill="x", pady=4)
        ttk.Button(side, text="현재 이미지 자동 제안 (Ctrl+R)", command=self.add_suggestions).pack(fill="x")

        buttons = ttk.Frame(root, padding=8)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="이전 (Alt+←)", command=self.previous).pack(side="left")
        ttk.Button(buttons, text="건너뛰기 (Alt+→)", command=self.skip).pack(side="left", padx=5)
        ttk.Button(buttons, text="저장 (Ctrl+S)", command=self.save).pack(side="left")
        ttk.Button(buttons, text="저장 후 다음 (Space)", command=self.save_next).pack(side="left", padx=5)
        ttk.Button(buttons, text="종료 (Ctrl+Q)", command=self.close).pack(side="right")
        ttk.Label(root, text="박스 목록: Ctrl/Shift 다중 선택, Ctrl+A 전체 선택. 빈 라벨은 객체가 없을 때만 저장하세요.",
                  padding=(8, 0, 8, 8)).pack(anchor="w")

        shortcuts = {
            "<space>": self.save_next,
            "<Control-s>": self.save,
            "<Control-d>": self.delete_box,
            "<Control-Shift-D>": self.delete_all_boxes,
            "<Control-r>": self.add_suggestions,
            "<Control-g>": self.augment,
            "<Control-q>": self.close,
            "<Alt-Left>": self.previous,
            "<Alt-Right>": self.skip,
        }
        for sequence, command in shortcuts.items():
            root.bind_class("LabelShortcuts", sequence, lambda event, action=command: self.shortcut(event, action))
        root.bind_class("LabelShortcuts", "<Control-a>", self.select_all_boxes)
        self.install_shortcuts(root)

        first_unlabeled = next(
            (i for i in range(len(images)) if not self.label_path(i).exists()), 0
        )
        for offset in range(len(images)):
            if self.show_image((first_unlabeled + offset) % len(images)):
                break

    def label_path(self, index):
        split, image_path = self.images[index]
        return self.dataset_dir / "labels" / split / f"{image_path.stem}.txt"

    def install_shortcuts(self, widget):
        tags = widget.bindtags()
        widget.bindtags(("LabelShortcuts",) + tags)
        for child in widget.winfo_children():
            self.install_shortcuts(child)

    def shortcut(self, event, action):
        if event.keysym == "space" and isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox)):
            return
        action()
        return "break"

    def select_all_boxes(self, event):
        if event.widget is self.box_list:
            self.box_list.selection_set(0, tk.END)
            return "break"

    def show_image(self, index):
        split, image_path = self.images[index]
        try:
            boxes = load_labels(self.label_path(index), self.classes)
            with Image.open(image_path) as image:
                original = image.convert("RGB")
            preview = original.copy()
            max_width = max(100, min(1100, self.root.winfo_screenwidth() - 300))
            max_height = max(100, min(700, self.root.winfo_screenheight() - 280))
            preview.thumbnail((max_width, max_height))
            photo = ImageTk.PhotoImage(preview)
        except (OSError, ValueError) as error:
            messagebox.showerror("이미지 또는 라벨 오류", str(error), parent=self.root)
            return False

        self.index = index
        self.boxes = boxes
        self.suggested_indices = set()
        self.dirty = False
        self.start_point = None
        self.photo = photo
        self.original = original
        self.width, self.height = preview.size
        self.canvas.config(width=self.width, height=self.height)
        self.progress.config(text=f"{index + 1}/{len(self.images)}  [{split}]  {image_path.name}")
        if image_path.stem.startswith(("클래스_", "class_")):
            class_part = image_path.stem.split("_", 2)[1]
            if class_part.isdigit() and int(class_part) in self.classes:
                self.class_combo.current(list(self.classes).index(int(class_part)))
        self.redraw()
        if not self.label_path(index).exists() and self.detector is not None:
            self.add_suggestions(quiet=True)
        else:
            self.suggestion_status.config(text="기존 라벨을 유지합니다." if self.label_path(index).exists()
                                          else "자동 제안 모델이 없습니다. 수동으로 라벨링하세요.")
        return True

    def redraw(self):
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.box_list.delete(0, tk.END)
        for index, (class_id, x, y, width, height) in enumerate(self.boxes):
            x1, y1 = (x - width / 2) * self.width, (y - height / 2) * self.height
            x2, y2 = (x + width / 2) * self.width, (y + height / 2) * self.height
            color = COLORS[class_id % len(COLORS)]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2)
            self.canvas.create_text(x1 + 3, y1 + 3, text=f"{index + 1}. {class_id}: {self.classes[class_id]}",
                                    fill=color, anchor="nw")
            marker = " [자동]" if index in self.suggested_indices else ""
            self.box_list.insert(tk.END, f"{index + 1}. {class_id}: {self.classes[class_id]}{marker}")

    def add_suggestions(self, quiet=False):
        if self.detector is None:
            if not quiet:
                messagebox.showwarning("자동 제안", "사용 가능한 자동 제안 모델이 없습니다.", parent=self.root)
            return
        self.suggestion_status.config(text="자동 제안 생성 중...")
        self.root.update_idletasks()
        try:
            additions = self.detector.suggest(self.original, self.boxes)
        except (OSError, RuntimeError, ValueError) as error:
            self.suggestion_status.config(text="자동 제안 실패: 수동으로 라벨링하세요.")
            messagebox.showerror("자동 제안 실패", str(error), parent=self.root)
            return
        if additions:
            start = len(self.boxes)
            self.boxes.extend(additions)
            self.suggested_indices.update(range(start, len(self.boxes)))
            self.dirty = True
            self.redraw()
            self.suggestion_status.config(text=f"자동 제안 {len(additions)}개: 확인·수정 후 저장하세요.")
        else:
            self.suggestion_status.config(text="추가할 자동 제안이 없습니다. 직접 확인하세요.")

    def point(self, event):
        return (max(0, min(event.x, self.width)), max(0, min(event.y, self.height)))

    def start_box(self, event):
        self.start_point = self.point(event)

    def drag_box(self, event):
        if self.start_point is not None:
            self.canvas.delete("preview")
            self.canvas.create_rectangle(*self.start_point, *self.point(event), outline="yellow", width=2, tags="preview")

    def finish_box(self, event):
        if self.start_point is None:
            return
        x1, y1 = self.start_point
        x2, y2 = self.point(event)
        self.start_point = None
        self.canvas.delete("preview")
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 2 or bottom - top < 2:
            return
        class_id = list(self.classes)[self.class_combo.current()]
        self.boxes.append((
            class_id, (left + right) / (2 * self.width), (top + bottom) / (2 * self.height),
            (right - left) / self.width, (bottom - top) / self.height,
        ))
        self.dirty = True
        self.redraw()

    def delete_box(self):
        selected = self.box_list.curselection()
        if selected:
            selected = set(selected)
            self.boxes = [box for index, box in enumerate(self.boxes) if index not in selected]
            self.suggested_indices = {
                item - sum(index < item for index in selected)
                for item in self.suggested_indices if item not in selected
            }
            self.dirty = True
            self.redraw()

    def delete_all_boxes(self):
        if not self.boxes or not messagebox.askyesno(
            "전체 삭제", "현재 이미지의 박스를 모두 삭제할까요?", parent=self.root
        ):
            return
        self.boxes.clear()
        self.suggested_indices.clear()
        self.dirty = True
        self.redraw()

    def save(self):
        if not self.boxes and not messagebox.askyesno(
            "빈 라벨 저장", "객체가 없는 이미지로 저장할까요?", parent=self.root
        ):
            return False
        try:
            save_labels(self.label_path(self.index), self.boxes)
        except OSError as error:
            messagebox.showerror("저장 실패", str(error), parent=self.root)
            return False
        changed = self.dirty
        self.dirty = False
        self.suggested_indices.clear()
        self.redraw()
        self.suggestion_status.config(text="라벨을 저장했습니다.")
        image_path = self.images[self.index][1]
        if changed and not image_path.stem.startswith(AUGMENTED_PREFIXES):
            augmented = [
                path
                for prefix in AUGMENTED_PREFIXES
                for path in (self.dataset_dir / "images" / "train").glob(f"{prefix}{image_path.stem}_*.jpg")
            ]
            if self.images[self.index][0] == "train" and augmented:
                messagebox.showwarning(
                    "기존 증강 라벨 확인",
                    f"이 원본으로 만든 증강 이미지 {len(augmented)}개의 라벨은 자동으로 변경되지 않습니다. "
                    "기존 증강 데이터를 확인하세요.",
                    parent=self.root,
                )
        return True

    def confirm_unsaved(self):
        if not self.dirty:
            return True
        choice = messagebox.askyesnocancel(
            "변경 사항", "현재 라벨을 저장할까요?\n아니요를 선택하면 변경 사항을 버립니다.", parent=self.root
        )
        if choice is None:
            return False
        return self.save() if choice else True

    def previous(self):
        if self.index > 0 and self.confirm_unsaved():
            self.move(-1)

    def skip(self):
        if self.index < len(self.images) - 1 and self.confirm_unsaved():
            self.move(1)
        elif self.index == len(self.images) - 1:
            messagebox.showinfo("마지막 이미지", "마지막 이미지입니다.", parent=self.root)

    def move(self, step):
        index = self.index + step
        while 0 <= index < len(self.images):
            if self.show_image(index):
                return
            index += step
        messagebox.showinfo("이동 완료", "더 이상 열 수 있는 이미지가 없습니다.", parent=self.root)

    def save_next(self):
        if (self.dirty or not self.label_path(self.index).exists()) and not self.save():
            return
        if self.index < len(self.images) - 1:
            self.move(1)
        else:
            missing = sum(not self.label_path(i).exists() for i in range(len(self.images)))
            message = f"라벨이 없는 이미지: {missing}개" if missing else "모든 이미지에 라벨 파일이 있습니다."
            messagebox.showinfo("저장 완료", message, parent=self.root)

    def augment(self):
        if self.suggested_indices:
            messagebox.showwarning(
                "자동 제안 확인",
                "증강 전에 자동 제안을 검토하고 저장하거나 삭제하세요.",
                parent=self.root,
            )
            return
        if self.dirty:
            if not messagebox.askyesno(
                "라벨 저장", "증강 전에 현재 라벨을 저장할까요?", parent=self.root
            ) or not self.save():
                return
        try:
            value = int(self.augment_count.get())
            if value <= 0:
                raise ValueError("1 이상의 정수를 입력하세요.")
            sources = augmentation_sources(self.dataset_dir, self.classes)
            if not sources:
                raise ValueError("train에 객체 박스가 저장된 원본 이미지가 없습니다.")
            count = value if self.augment_mode.current() == 0 else len(sources) * (value - 1)
            if count <= 0:
                raise ValueError("원본 기준 배수는 2 이상이어야 합니다.")
        except (OSError, ValueError) as error:
            messagebox.showerror("증강 설정 오류", str(error), parent=self.root)
            return

        if not messagebox.askyesno(
            "증강 확인",
            f"train 원본 {len(sources)}장에서 이미지 {count}개를 추가합니다.\n"
            "기존 증강 이미지는 원본에서 제외하고 그대로 보관합니다.\n"
            "빈 라벨은 제외하며 val/test는 변경하지 않습니다.",
            parent=self.root,
        ):
            return

        current_image = self.images[self.index]

        def update_progress(done, total):
            self.augment_status.config(text=f"생성 중: {done}/{total}")
            self.root.update_idletasks()

        try:
            augment_dataset(self.dataset_dir, sources, count, update_progress)
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "증강 실패", f"이미 생성된 파일은 유지됩니다.\n{error}", parent=self.root
            )
        else:
            messagebox.showinfo("증강 완료", f"학습 이미지 {count}개를 추가했습니다.", parent=self.root)
        finally:
            self.augment_status.config(text="train의 라벨 있는 원본만 사용")
            self.images = find_images(self.dataset_dir)
            self.index = self.images.index(current_image)
            self.progress.config(
                text=f"{self.index + 1}/{len(self.images)}  [{current_image[0]}]  {current_image[1].name}"
            )

    def close(self):
        if self.confirm_unsaved():
            self.root.destroy()


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        classes = load_classes(CONFIG_PATH)
        images = find_images(DATASET_DIR)
        min_size = simpledialog.askinteger(
            "최소 이미지 크기",
            "가로 또는 세로가 입력한 px 이하인 이미지를 제외합니다.\n0을 입력하면 제외하지 않습니다.",
            initialvalue=32, minvalue=0, parent=root,
        )
        if min_size is None:
            root.destroy()
            return
        small = find_small_images(images, min_size)
        if small:
            if not messagebox.askyesno(
                "작은 이미지 제외",
                f"작은 이미지 {len(small)}개와 해당 라벨을 excluded 폴더로 이동할까요?\n"
                "파일은 삭제되지 않으며 학습에서 제외됩니다.",
                parent=root,
            ):
                root.destroy()
                return
            exclude_small_images(DATASET_DIR, small)
            excluded = set(small)
            images = [item for item in images if item not in excluded]
            if not images:
                messagebox.showinfo("이미지 없음", "모든 이미지가 제외되었습니다.", parent=root)
                root.destroy()
                return
        detector, warning = load_auto_labeler(classes)
        if warning:
            messagebox.showwarning("자동 제안 모델", warning, parent=root)
        app = LabelingApp(root, DATASET_DIR, classes, images, detector)
        if app.photo is None:
            root.destroy()
            return
    except (OSError, ValueError, yaml.YAMLError) as error:
        messagebox.showerror("실행 오류", str(error), parent=root)
        root.destroy()
        return
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
