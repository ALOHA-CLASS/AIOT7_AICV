"""수집한 이미지에서 가장 큰 얼굴을 선택해 학습용 이미지로 저장합니다.

별도 저장 결과에는 이미지와 분할 폴더만 포함됩니다. YOLO 객체 탐지에
사용하려면 필요한 데이터셋 설정과 라벨을 별도로 준비해야 합니다.
"""

import os
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset"
OUTPUT_DIR = BASE_DIR / "face_crops"
CASCADE_PATH = BASE_DIR.parent.parent / "CHAPTER03" / "05.Harr Cascade 얼굴 검출" / "haarcascade_frontalface_default.xml"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(dataset_dir):
    images = []
    for split in SPLITS:
        image_dir = dataset_dir / "images" / split
        if image_dir.is_dir():
            images.extend(
                (split, path) for path in sorted(image_dir.iterdir())
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
    return images


def create_detector():
    try:
        model = CASCADE_PATH.read_text(encoding="utf-8")
        storage = cv2.FileStorage(model, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            detector = cv2.CascadeClassifier()
            if not storage.isOpened() or not detector.read(storage.getFirstTopLevelNode()) or detector.empty():
                raise RuntimeError(f"얼굴 검출 모델을 불러올 수 없습니다: {CASCADE_PATH}")
        finally:
            storage.release()
    except OSError as error:
        raise RuntimeError(f"얼굴 검출 모델을 읽을 수 없습니다: {CASCADE_PATH}\n{error}") from error
    return detector


def crop_face(image, detector, max_size):
    if max_size <= 0:
        raise ValueError("최대 크기는 1 이상의 정수여야 합니다.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None
    x, y, width, height = (int(value) for value in max(faces, key=lambda face: face[2] * face[3]))
    left, top = max(0, x), max(0, y)
    right, bottom = min(image.width, x + width), min(image.height, y + height)
    if right <= left or bottom <= top:
        raise ValueError("검출된 얼굴 영역이 이미지 범위를 벗어났습니다.")
    face = image.crop((left, top, right, bottom))
    face.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return face


def save_crop(dataset_dir, output_dir, split, source, detector, max_size, overwrite):
    if overwrite:
        label = dataset_dir / "labels" / split / f"{source.stem}.txt"
        if label.exists():
            raise ValueError(f"기존 라벨이 있어 원본을 변경할 수 없습니다: {label}")
        target = source
    else:
        target = output_dir / "images" / split / source.name

    with Image.open(source) as image:
        image_format = image.format
        face = crop_face(image, detector, max_size)
    if face is None:
        return None
    if not image_format:
        raise ValueError(f"이미지 형식을 알 수 없습니다: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        try:
            with target.open("xb") as file:
                try:
                    face.save(file, format=image_format)
                except (OSError, ValueError):
                    file.close()
                    target.unlink()
                    raise
        except FileExistsError as error:
            raise FileExistsError(f"이미 저장된 파일은 덮어쓰지 않습니다: {target}") from error
    else:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
                temp_path = Path(file.name)
                face.save(file, format=image_format)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
    return target


class FaceCropApp:
    def __init__(self, root, dataset_dir=DATASET_DIR, output_dir=OUTPUT_DIR):
        self.root = root
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.images = find_images(dataset_dir)
        self.checked = set()
        self.preview = None
        self.running = False

        root.title("얼굴 크롭")
        root.geometry("1000x700")
        root.minsize(750, 500)

        ttk.Label(root, text=f"원본: {dataset_dir / 'images'}").pack(anchor="w", padx=10, pady=(10, 0))
        ttk.Label(root, text=f"별도 저장: {output_dir / 'images'} (train/val/test 유지)").pack(anchor="w", padx=10)
        ttk.Label(root, text="이미지마다 가장 큰 정면 얼굴을 저장합니다. 검출 결과와 인물을 확인하세요.").pack(anchor="w", padx=10)

        options = ttk.Frame(root)
        options.pack(fill="x", padx=10, pady=8)
        self.all_var = tk.BooleanVar(value=False)
        self.all_check = ttk.Checkbutton(options, text="전체 선택", variable=self.all_var, command=self.toggle_all)
        self.all_check.pack(side="left", padx=(0, 15))
        self.mode = tk.StringVar(value="copy")
        self.copy_radio = ttk.Radiobutton(options, text="다른 이미지로 저장", variable=self.mode, value="copy")
        self.copy_radio.pack(side="left")
        self.overwrite_radio = ttk.Radiobutton(options, text="기존 이미지에 덮어쓰기", variable=self.mode, value="overwrite")
        self.overwrite_radio.pack(side="left", padx=10)
        ttk.Label(options, text="최대 크기(px):").pack(side="left", padx=(10, 2))
        self.max_size = tk.StringVar(value="512")
        self.size_entry = ttk.Entry(options, textvariable=self.max_size, width=7)
        self.size_entry.pack(side="left")
        self.start_button = ttk.Button(options, text="선택한 이미지 크롭", command=self.start)
        self.start_button.pack(side="right")

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10)
        listing = ttk.Frame(body)
        body.add(listing, weight=2)
        self.tree = ttk.Treeview(listing, columns=("check", "split", "name"), show="headings", selectmode="browse")
        self.tree.heading("check", text="선택")
        self.tree.heading("split", text="분할")
        self.tree.heading("name", text="파일명")
        self.tree.column("check", width=50, anchor="center", stretch=False)
        self.tree.column("split", width=60, anchor="center", stretch=False)
        self.tree.column("name", width=330)
        scrollbar = ttk.Scrollbar(listing, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tree.bind("<Button-1>", self.click_row)
        self.tree.bind("<<TreeviewSelect>>", self.show_preview)
        for index, (split, path) in enumerate(self.images):
            self.tree.insert("", "end", iid=str(index), values=("☐", split, path.name))

        self.preview_label = ttk.Label(body, text="이미지를 선택하면 미리보기가 표시됩니다.", anchor="center")
        body.add(self.preview_label, weight=1)
        self.status = tk.StringVar(value=f"이미지 {len(self.images)}개 | 선택 0개")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=10, pady=5)
        self.log = tk.Text(root, height=8, state="disabled", wrap="word")
        self.log.pack(fill="x", padx=10, pady=(0, 10))
        if not self.images:
            self.write_log("수집된 이미지가 없습니다. 먼저 이미지 수집 프로그램을 실행하세요.")

    def write_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_check(self, index):
        self.tree.set(str(index), "check", "☑" if index in self.checked else "☐")

    def toggle_all(self):
        self.checked = set(range(len(self.images))) if self.all_var.get() else set()
        for index in range(len(self.images)):
            self.update_check(index)
        self.update_status()

    def click_row(self, event):
        if self.running or self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#1":
            return
        row = self.tree.identify_row(event.y)
        if not row:
            return
        index = int(row)
        if index in self.checked:
            self.checked.remove(index)
        else:
            self.checked.add(index)
        self.update_check(index)
        self.all_var.set(bool(self.images) and len(self.checked) == len(self.images))
        self.update_status()

    def update_status(self):
        self.status.set(f"이미지 {len(self.images)}개 | 선택 {len(self.checked)}개")

    def show_preview(self, event=None):
        selected = self.tree.selection()
        if not selected:
            return
        path = self.images[int(selected[0])][1]
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((380, 380), Image.Resampling.LANCZOS)
                self.preview = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.preview, text="")
        except (OSError, ValueError) as error:
            self.preview = None
            self.preview_label.configure(image="", text=f"미리보기 실패:\n{error}")

    def start(self):
        if self.running:
            return
        if not self.checked:
            messagebox.showwarning("선택 필요", "크롭할 이미지를 선택하세요.", parent=self.root)
            return
        try:
            max_size = int(self.max_size.get())
            if max_size <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("입력 오류", "최대 크기는 1 이상의 정수로 입력하세요.", parent=self.root)
            return
        overwrite = self.mode.get() == "overwrite"
        if overwrite and not messagebox.askyesno(
            "원본 덮어쓰기", "선택한 원본 이미지가 변경됩니다. 되돌릴 수 없습니다.\n계속하시겠습니까?",
            parent=self.root,
        ):
            return
        try:
            detector = create_detector()
        except (RuntimeError, cv2.error) as error:
            messagebox.showerror("검출기 오류", str(error), parent=self.root)
            return
        self.running = True
        for widget in (self.all_check, self.copy_radio, self.overwrite_radio, self.size_entry, self.start_button):
            widget.configure(state="disabled")
        self.root.after(1, self.process_next, iter(sorted(self.checked)), detector, max_size, overwrite, [0, 0, 0])

    def process_next(self, indices, detector, max_size, overwrite, counts):
        index = next(indices, None)
        if index is None:
            self.running = False
            for widget in (self.all_check, self.copy_radio, self.overwrite_radio, self.size_entry, self.start_button):
                widget.configure(state="normal")
            summary = f"완료: 저장 {counts[0]}개 / 얼굴 미검출 {counts[1]}개 / 오류 {counts[2]}개"
            self.status.set(summary)
            self.write_log(summary)
            messagebox.showinfo("처리 완료", summary, parent=self.root)
            self.show_preview()
            return
        split, path = self.images[index]
        try:
            target = save_crop(self.dataset_dir, self.output_dir, split, path, detector, max_size, overwrite)
            if target is None:
                counts[1] += 1
                self.write_log(f"[얼굴 미검출] {split}/{path.name}")
            else:
                counts[0] += 1
                self.write_log(f"[저장] {target}")
        except (OSError, ValueError, cv2.error) as error:
            counts[2] += 1
            self.write_log(f"[오류] {split}/{path.name}: {error}")
        self.status.set(f"처리 중: 저장 {counts[0]}개 / 얼굴 미검출 {counts[1]}개 / 오류 {counts[2]}개")
        self.root.after(1, self.process_next, indices, detector, max_size, overwrite, counts)


def main():
    root = tk.Tk()
    FaceCropApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
