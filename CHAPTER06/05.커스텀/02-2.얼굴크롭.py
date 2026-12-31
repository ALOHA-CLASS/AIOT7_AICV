"""수집한 이미지에서 가장 큰 얼굴을 선택해 학습용 이미지로 저장합니다.

별도 저장한 크롭은 검수 후 원본을 보존하면서 같은 분할의 데이터셋으로
이동하거나 삭제할 수 있습니다. 이동한 이미지는 새로 라벨링해야 합니다.
"""

import os
import re
import shutil
import tempfile
import tkinter as tk
import uuid
from glob import escape
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset"
OUTPUT_DIR = BASE_DIR / "face_crops"
CASCADE_PATH = BASE_DIR / "models" / "haarcascade_frontalface_default.xml"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_class_id(path):
    match = re.match(r"^(?:class|클래스)_(\d+)(?:_|$)", path.stem, re.IGNORECASE)
    return int(match.group(1)) if match else None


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


def check_crop_label(output_dir, split, source):
    label = output_dir / "labels" / split / f"{source.stem}.txt"
    if label.exists():
        raise ValueError(f"크롭에 연결된 라벨이 있어 처리할 수 없습니다: {label}")


def move_crop(dataset_dir, output_dir, split, source):
    check_crop_label(output_dir, split, source)
    target_dir = dataset_dir / "images" / split
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem[:100]}_crop_{uuid.uuid4().hex}"
    target = target_dir / f"{stem}{source.suffix}"
    label = dataset_dir / "labels" / split / f"{stem}.txt"
    if label.exists() or any(target_dir.glob(f"{escape(stem)}.*")):
        raise FileExistsError(f"대상 이미지 또는 라벨이 이미 존재합니다: {target}")
    created = False
    try:
        with source.open("rb") as source_file, target.open("xb") as target_file:
            created = True
            shutil.copyfileobj(source_file, target_file)
        source.unlink()
    except OSError as error:
        if created:
            try:
                target.unlink()
            except OSError as cleanup_error:
                raise OSError(f"{error}\n대상 파일을 정리하지 못했습니다: {target}\n{cleanup_error}") from error
        raise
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
        self.visible = []
        self.auto_selected = None
        self.review_result = ""

        root.title("얼굴 크롭")
        root.geometry("1000x700")
        root.minsize(750, 500)

        ttk.Label(root, text=f"원본: {dataset_dir / 'images'}").pack(anchor="w", padx=10, pady=(10, 0))
        ttk.Label(root, text=f"별도 저장: {output_dir / 'images'} (train/val/test 유지)").pack(anchor="w", padx=10)
        ttk.Label(root, text="이미지마다 가장 큰 정면 얼굴을 저장합니다. 검출 결과와 인물을 확인하세요.").pack(anchor="w", padx=10)

        views = ttk.Frame(root)
        views.pack(fill="x", padx=10, pady=(5, 0))
        self.view_mode = tk.StringVar(value="source")
        self.source_view = ttk.Radiobutton(
            views, text="1. 원본 이미지 크롭", variable=self.view_mode, value="source", command=self.switch_view
        )
        self.source_view.pack(side="left")
        self.review_view = ttk.Radiobutton(
            views, text="2. 크롭 결과 검수", variable=self.view_mode, value="review", command=self.switch_view
        )
        self.review_view.pack(side="left", padx=10)
        ttk.Label(views, text="검수 후 이동한 이미지는 별도 라벨링이 필요합니다.").pack(side="left")

        options = ttk.Frame(root)
        options.pack(fill="x", padx=10, pady=8)
        self.all_var = tk.BooleanVar(value=False)
        self.all_check = ttk.Checkbutton(options, text="표시된 이미지 전체 선택", variable=self.all_var, command=self.toggle_all)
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
        self.start_button = ttk.Button(options, text="선택한 이미지 크롭 (Ctrl+Enter)", command=self.start)
        self.start_button.pack(side="right")

        review_actions = ttk.Frame(root)
        review_actions.pack(fill="x", padx=10, pady=(0, 5))
        self.move_button = ttk.Button(review_actions, text="선택한 크롭 이동 (Space)",
                                      command=lambda: self.review_action("move"), state="disabled")
        self.move_button.pack(side="left")
        self.delete_button = ttk.Button(review_actions, text="선택한 크롭 삭제 (Ctrl+D)",
                                        command=lambda: self.review_action("delete"), state="disabled")
        self.delete_button.pack(side="left", padx=5)
        ttk.Label(review_actions, text="숨김 선택도 처리 | 삭제는 확인 없이 영구 삭제 | ↑↓ 선택 이동").pack(side="left")

        filters = ttk.Frame(root)
        filters.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(filters, text="클래스 ID:").pack(side="left")
        self.class_filter = ttk.Combobox(filters, state="readonly", width=10, values=(
            "전체", *sorted({str(class_id) for _, path in self.images
                             if (class_id := image_class_id(path)) is not None}, key=int)
        ))
        self.class_filter.current(0)
        self.class_filter.pack(side="left", padx=5)
        self.class_filter.bind("<<ComboboxSelected>>", self.class_selected)
        ttk.Label(filters, text="파일명 검색 (Ctrl+F):").pack(side="left", padx=(10, 0))
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(filters, textvariable=self.search_var)
        self.search_entry.pack(side="left", padx=5, fill="x", expand=True)
        self.search_var.trace_add("write", self.filter_images)
        ttk.Label(filters, text="Ctrl/Shift: 다중 선택 | Ctrl+A: 표시된 전체 선택").pack(side="left")

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10)
        listing = ttk.Frame(body)
        body.add(listing, weight=2)
        self.tree = ttk.Treeview(listing, columns=("check", "split", "name"), show="headings", selectmode="extended")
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
        self.tree.bind("<<TreeviewSelect>>", self.selection_changed)
        self.tree.bind("<Control-a>", self.select_visible)
        self.tree.bind("<KeyPress>", self.block_tree_while_running)
        self.tree.bind("<BackSpace>", self.review_uncheck)
        self.tree.bind("<Up>", self.review_navigate)
        self.tree.bind("<Down>", self.review_navigate)
        root.bind("<Control-Return>", self.start_shortcut)
        root.bind("<Control-f>", self.focus_search)
        root.bind_class("ReviewShortcuts", "<space>", self.review_shortcut)
        root.bind_class("ReviewShortcuts", "<Control-d>", self.review_shortcut)

        self.preview_label = ttk.Label(body, text="이미지를 선택하면 미리보기가 표시됩니다.", anchor="center")
        body.add(self.preview_label, weight=1)
        self.status = tk.StringVar(value=f"이미지 {len(self.images)}개 | 선택 0개")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=10, pady=5)
        self.log = tk.Text(root, height=8, state="disabled", wrap="word")
        self.log.pack(fill="x", padx=10, pady=(0, 10))
        self.install_shortcuts(root)
        self.filter_images()
        if not self.images:
            self.write_log("수집된 이미지가 없습니다. 먼저 이미지 수집 프로그램을 실행하세요.")

    def write_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def install_shortcuts(self, widget):
        widget.bindtags(("ReviewShortcuts",) + widget.bindtags())
        for child in widget.winfo_children():
            self.install_shortcuts(child)

    def review_shortcut(self, event):
        if self.view_mode.get() != "review" or (
            isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text))
            and event.widget is not self.class_filter
        ):
            return
        if not self.running:
            self.review_action("delete" if event.keysym.lower() == "d" else "move")
        return "break"

    def set_controls(self):
        idle = not self.running
        source = self.view_mode.get() == "source"
        for widget in (self.source_view, self.review_view, self.all_check, self.search_entry):
            widget.configure(state="normal" if idle else "disabled")
        for widget in (self.copy_radio, self.overwrite_radio, self.size_entry, self.start_button):
            widget.configure(state="normal" if idle and source else "disabled")
        for widget in (self.move_button, self.delete_button):
            widget.configure(state="normal" if idle and not source else "disabled")
        self.class_filter.configure(state="readonly" if idle else "disabled")

    def reload_images(self, selected=()):
        directory = self.dataset_dir if self.view_mode.get() == "source" else self.output_dir
        self.images = find_images(directory)
        self.auto_selected = None
        self.checked = {index for index, item in enumerate(self.images) if item in selected}
        values = ("전체", *sorted({str(class_id) for _, path in self.images
                                 if (class_id := image_class_id(path)) is not None}, key=int))
        current = self.class_filter.get()
        if self.view_mode.get() == "review" and current and current not in values:
            values += (current,)
        self.class_filter.configure(values=values)
        self.class_filter.set(current if current in values else "전체")
        self.filter_images()

    def switch_view(self):
        if self.running:
            return
        self.review_result = ""
        self.search_var.set("")
        self.class_filter.set("전체")
        self.reload_images()
        self.set_controls()
        if self.view_mode.get() == "review":
            self.select_first_if_empty()
            self.tree.focus_set()

    def update_check(self, index):
        if self.tree.exists(str(index)):
            self.tree.set(str(index), "check", "☑" if index in self.checked else "☐")

    def filter_images(self, *args):
        if self.running:
            return
        self.clear_auto_selection()
        class_filter = self.class_filter.get()
        search = self.search_var.get().strip().casefold()
        self.tree.delete(*self.tree.get_children())
        self.visible = [
            index for index, (_, path) in enumerate(self.images)
            if (class_filter == "전체" or image_class_id(path) == int(class_filter))
            and search in path.name.casefold()
        ]
        for index in self.visible:
            split, path = self.images[index]
            self.tree.insert("", "end", iid=str(index),
                             values=("☑" if index in self.checked else "☐", split, path.name))
        self.tree.selection_set([str(index) for index in self.visible if index in self.checked])
        if self.view_mode.get() == "review" and self.visible:
            self.tree.focus(str(self.visible[0]))
            self.tree.see(str(self.visible[0]))
        self.show_preview()
        self.update_status()

    def class_selected(self, event):
        self.filter_images()
        if self.view_mode.get() == "review":
            self.select_first_if_empty()
            self.tree.focus_set()

    def clear_auto_selection(self):
        if self.auto_selected is not None and self.auto_selected in self.images:
            index = self.images.index(self.auto_selected)
            self.checked.discard(index)
            if self.tree.exists(str(index)):
                self.tree.selection_remove(str(index))
        self.auto_selected = None

    def select_first_if_empty(self):
        if self.checked or not self.visible:
            return
        index = self.visible[0]
        self.auto_selected = self.images[index]
        self.checked.add(index)
        self.update_check(index)
        self.tree.selection_set(str(index))
        self.tree.focus(str(index))
        self.tree.see(str(index))
        self.show_preview()
        self.update_status()

    def review_uncheck(self, event):
        if self.running:
            return "break"
        if self.view_mode.get() != "review" or event.state & 0x000D:
            return
        self.auto_selected = None
        row = self.tree.focus()
        if row and int(row) in self.visible:
            self.checked.discard(int(row))
            self.update_check(int(row))
            self.tree.selection_remove(row)
            self.update_status()
        return "break"

    def review_navigate(self, event):
        if self.running:
            return "break"
        if self.view_mode.get() != "review" or event.state & 0x000D:
            return
        self.auto_selected = None
        self.move_review_cursor(-1 if event.keysym == "Up" else 1)
        return "break"

    def move_review_cursor(self, step):
        if not self.visible:
            return
        row = self.tree.focus()
        index = int(row) if row and int(row) in self.visible else self.visible[0]
        position = max(0, min(len(self.visible) - 1, self.visible.index(index) + step))
        row = str(self.visible[position])
        self.tree.focus(row)
        self.tree.see(row)
        self.tree.selection_set(row)
        self.show_preview()
        self.update_status()

    def select_visible(self, event=None):
        if not self.running:
            self.auto_selected = None
            self.tree.selection_set([str(index) for index in self.visible])
            self.selection_changed()
        return "break"

    def block_tree_while_running(self, event):
        if self.running:
            return "break"

    def start_shortcut(self, event):
        self.start()
        return "break"

    def focus_search(self, event):
        if not self.running:
            self.search_entry.focus_set()
        return "break"

    def toggle_all(self):
        self.auto_selected = None
        if self.all_var.get():
            self.checked.update(self.visible)
        else:
            self.checked.difference_update(self.visible)
        for index in self.visible:
            self.update_check(index)
        self.tree.selection_set([str(index) for index in self.visible if index in self.checked])
        self.update_status()

    def click_row(self, event):
        if self.running:
            return "break"
        self.auto_selected = None
        if self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#1":
            return
        if event.state & 0x0005:  # Shift or Control: let Treeview extend the selection.
            return
        row = self.tree.identify_row(event.y)
        if not row:
            return
        self.tree.focus_set()
        index = int(row)
        if index in self.checked:
            self.checked.remove(index)
        else:
            self.checked.add(index)
        self.update_check(index)
        self.tree.focus(row)
        if index in self.checked:
            self.tree.selection_add(row)
        else:
            self.tree.selection_remove(row)
        self.show_preview()
        self.update_status()
        return "break"

    def selection_changed(self, event=None):
        if self.running:
            return
        self.checked.difference_update(self.visible)
        self.checked.update(int(row) for row in self.tree.selection())
        for index in self.visible:
            self.update_check(index)
        self.update_status()
        self.show_preview()

    def update_status(self):
        self.all_var.set(bool(self.visible) and all(index in self.checked for index in self.visible))
        text = f"이미지 {len(self.images)}개 | 표시 {len(self.visible)}개 | 선택 {len(self.checked)}개"
        hidden = len(self.checked.difference(self.visible))
        if hidden:
            text += f" (숨김 {hidden}개)"
        row = self.tree.focus()
        if self.view_mode.get() == "review" and row and int(row) in self.visible:
            index = int(row)
            text += f" | 검수 {self.visible.index(index) + 1}/{len(self.visible)}: {self.images[index][1].name}"
        if self.view_mode.get() == "review" and self.review_result:
            text = f"{self.review_result} | {text}"
        self.status.set(text)

    def show_preview(self, event=None):
        selected = self.tree.selection()
        focused = self.tree.focus()
        if self.view_mode.get() == "review" and focused and int(focused) in self.visible:
            row = focused
        elif selected:
            row = focused if focused in selected else selected[0]
        else:
            self.preview = None
            self.preview_label.configure(image="", text="이미지를 선택하면 미리보기가 표시됩니다.")
            return
        path = self.images[int(row)][1]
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
        if self.running or self.view_mode.get() != "source":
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
        self.set_controls()
        self.root.after(1, self.process_next, iter(sorted(self.checked)), detector, max_size, overwrite, [0, 0, 0])

    def process_next(self, indices, detector, max_size, overwrite, counts):
        index = next(indices, None)
        if index is None:
            self.running = False
            self.set_controls()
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

    def review_action(self, action):
        if self.running or self.view_mode.get() != "review":
            return
        if not self.checked:
            self.status.set("검수할 크롭 이미지를 선택하세요.")
            return
        selected = [self.images[index] for index in sorted(self.checked)]
        if action not in ("move", "delete"):
            raise ValueError(f"알 수 없는 검수 작업: {action}")
        self.auto_selected = None
        self.review_result = ""
        self.running = True
        self.set_controls()
        self.root.after(1, self.process_review, iter(selected), action, set(selected), [0, 0])

    def process_review(self, items, action, remaining, counts):
        item = next(items, None)
        if item is None:
            self.running = False
            self.reload_images(remaining)
            self.set_controls()
            if not counts[1]:
                self.select_first_if_empty()
            elif self.tree.selection():
                self.tree.focus(self.tree.selection()[0])
                self.show_preview()
            self.tree.focus_set()
            summary = f"완료: {'이동' if action == 'move' else '삭제'} {counts[0]}개 / 오류 {counts[1]}개"
            self.review_result = summary + (" (상세 내용은 로그 확인)" if counts[1] else "")
            self.update_status()
            self.write_log(summary)
            return
        split, path = item
        try:
            if action == "move":
                target = move_crop(self.dataset_dir, self.output_dir, split, path)
                self.write_log(f"[이동] {path} → {target}")
            else:
                check_crop_label(self.output_dir, split, path)
                path.unlink()
                self.write_log(f"[삭제] {path}")
            remaining.remove(item)
            counts[0] += 1
        except (OSError, ValueError) as error:
            counts[1] += 1
            self.write_log(f"[오류] {path}: {error}")
        self.status.set(f"처리 중: 완료 {counts[0]}개 / 오류 {counts[1]}개")
        self.root.after(1, self.process_review, items, action, remaining, counts)


def main():
    root = tk.Tk()
    FaceCropApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
