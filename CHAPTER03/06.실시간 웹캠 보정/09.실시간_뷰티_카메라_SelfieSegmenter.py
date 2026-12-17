"""Selfie Segmenter CPU 뷰티 카메라.

실행 (저장소 루트 PowerShell):
  .\\CHAPTER03\\.venv\\Scripts\\python.exe "CHAPTER03\\06.실시간 웹캠 보정\\09.실시간_뷰티_카메라_SelfieSegmenter.py"

models 폴더에 face_landmarker.task와 selfie_segmenter.tflite가 필요합니다.
사람 영역 모델이므로 머리카락이 보정 마스크에 포함될 수 있습니다.
"""

import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import time
from pathlib import Path


class FaceLandmarkerVideo:
    """OpenCV BGR 프레임을 MediaPipe Tasks VIDEO 모드로 분석합니다."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=Path(model_path).read_bytes()
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.last_timestamp_ms = -1

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(
            time.monotonic_ns() // 1_000_000, self.last_timestamp_ms + 1
        )
        self.last_timestamp_ms = timestamp_ms
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self):
        self.landmarker.close()


def create_face_landmarker(model_path=None):
    return FaceLandmarkerVideo(model_path)


# ---------------------------------------------------------
# 1. 얼굴 랜드마크 인덱스
# ---------------------------------------------------------

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109
]

LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [362, 263, 386, 374]
LEFT_EYE_CONTOUR = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]
RIGHT_EYE_CONTOUR = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]
NOSE = [1, 2, 98, 327, 168]
MOUTH = [61, 291, 13, 14]

LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [300, 293, 334, 296, 336]
LEFT_CHEEK = [50, 101, 205, 187, 123]
RIGHT_CHEEK = [280, 330, 425, 411, 352]


# ---------------------------------------------------------
# 2. 랜드마크 좌표 계산
# ---------------------------------------------------------

def landmark_points(face_landmarks, indices, width, height):
    points = []

    for index in indices:
        point = face_landmarks[index]
        x = int(point.x * width)
        y = int(point.y * height)
        points.append((x, y))

    return np.array(points, dtype=np.int32)


def point_center(points):
    center = np.mean(points, axis=0)
    return int(center[0]), int(center[1])


def face_geometry(face_landmarks, width, height):
    # 얼굴 윤곽 좌표를 구합니다.
    oval = landmark_points(
        face_landmarks, FACE_OVAL, width, height
    )

    # 얼굴 윤곽의 바운딩 박스를 구합니다.
    x, y, w, h = cv2.boundingRect(oval)

    return oval, (x, y, w, h)


# ---------------------------------------------------------
# 3. 얼굴 피부 세그멘테이션 마스크
# ---------------------------------------------------------

SEGMENTATION_MODEL_NAME = "selfie_segmenter.tflite"


def create_skin_segmenter(model_path=None):
    if model_path is None:
        script_dir = Path(__file__).resolve().parent
        model_path = script_dir / "models" / SEGMENTATION_MODEL_NAME
        if not model_path.is_file():
            model_path = script_dir / SEGMENTATION_MODEL_NAME
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Selfie Segmenter 모델 파일이 필요합니다: {model_path}")
    options = mp.tasks.vision.ImageSegmenterOptions(
        # Windows 네이티브 파일 로더의 한글 경로 문제를 피합니다.
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_category_mask=False,
        output_confidence_masks=True
    )
    return mp.tasks.vision.ImageSegmenter.create_from_options(options)


def create_face_skin_mask(frame, face_landmarks, person_confidence):
    """사람 영역과 이마 위쪽까지 확장한 얼굴 영역을 결합합니다."""
    height, width = frame.shape[:2]
    confidence = cv2.resize(
        person_confidence.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    mask = np.where(confidence >= 0.35, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    oval = landmark_points(face_landmarks, FACE_OVAL, width, height)
    _, _, _, face_height = cv2.boundingRect(oval)
    forehead = landmark_points(
        face_landmarks, [10, 338, 297, 332, 284, 109, 67, 103, 54],
        width, height
    )
    forehead[:, 1] -= max(1, round(face_height * 0.12))
    face_region = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(face_region, cv2.convexHull(np.vstack((oval, forehead))), 255)
    mask = cv2.bitwise_and(mask, face_region)

    excluded = np.zeros((height, width), dtype=np.uint8)
    for indices in (
        LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR,
        LEFT_BROW, RIGHT_BROW, LIPS
    ):
        points = landmark_points(face_landmarks, indices, width, height)
        cv2.fillConvexPoly(excluded, cv2.convexHull(points), 255)

    excluded = cv2.dilate(
        excluded,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1
    )
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(excluded))
    return cv2.GaussianBlur(mask, (11, 11), 0)


# ---------------------------------------------------------
# 4. 피부 보정
# ---------------------------------------------------------

def smooth_skin(frame, mask, strength):
    if strength <= 0:
        return frame

    strength = float(np.clip(strength, 0, 300))
    level = strength / 100.0

    smooth = cv2.bilateralFilter(frame, 15, 80, 80)
    base = cv2.GaussianBlur(frame, (0, 0), 5)
    detail = frame.astype(np.float32) - base.astype(np.float32)
    detail_ratio = max(0.0, 0.45 - level * 0.3)
    detailed_smooth = np.clip(
        smooth.astype(np.float32) + detail * detail_ratio,
        0, 255
    ).astype(np.uint8)

    if strength > 100:
        sigma = 80 + strength * 0.8
        detailed_smooth = cv2.bilateralFilter(
            detailed_smooth, 15, sigma, sigma
        )

    alpha = (
        mask.astype(np.float32) / 255.0 * min(level, 1.0)
    )[:, :, None]
    result = (
        frame.astype(np.float32) * (1.0 - alpha)
        + detailed_smooth.astype(np.float32) * alpha
    )
    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------
# 4. 톤 보정
# ---------------------------------------------------------

def adjust_tone(frame, brightness, saturation, warmth):
    hsv = cv2.cvtColor(
        frame, cv2.COLOR_BGR2HSV
    ).astype(np.float32)

    # 밝기와 채도를 조절합니다.
    hsv[:, :, 2] = np.clip(
        hsv[:, :, 2] + brightness, 0, 255
    )

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1] * saturation, 0, 255
    )

    result = cv2.cvtColor(
        hsv.astype(np.uint8), cv2.COLOR_HSV2BGR
    ).astype(np.float32)

    # 따뜻한 색감은 Red를 높이고 Blue를 낮춥니다.
    result[:, :, 2] += warmth
    result[:, :, 0] -= warmth

    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------
# 5. 얼굴형 보정
# ---------------------------------------------------------

def warp_face_width(frame, center, radius, amount):
    height, width = frame.shape[:2]

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    cx, cy = center
    dx = map_x - cx
    dy = map_y - cy

    distance = np.sqrt(dx ** 2 + dy ** 2)
    weight = np.exp(
        -(distance ** 2) / (2 * radius ** 2)
    )

    strength = np.clip(amount, -0.25, 0.25)

    # 얼굴 중심에서 좌우 방향으로만 변형합니다.
    map_x = map_x + dx * strength * weight

    return cv2.remap(
        frame, map_x, map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )


# ---------------------------------------------------------
# 6. 눈·코·입·눈썹 국소 워핑
# ---------------------------------------------------------

def warp_local(frame, center, radius_x, radius_y, scale):
    height, width = frame.shape[:2]

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    cx, cy = center
    dx = map_x - cx
    dy = map_y - cy

    normalized = (
        (dx / max(radius_x, 1)) ** 2
        + (dy / max(radius_y, 1)) ** 2
    )

    weight = np.clip(1.0 - normalized, 0.0, 1.0)
    weight = weight ** 2

    scale = float(np.clip(scale, 0.75, 1.30))

    source_x = cx + dx / (
        1.0 + (scale - 1.0) * weight
    )
    source_y = cy + dy / (
        1.0 + (scale - 1.0) * weight
    )

    return cv2.remap(
        frame,
        source_x.astype(np.float32),
        source_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )


# ---------------------------------------------------------
# 7. 얼굴 부위별 효과 적용
# ---------------------------------------------------------

def apply_feature_warp(frame, face_landmarks, width, height, settings):
    # 각 부위의 중심점을 계산합니다.
    features = [
        (LEFT_EYE, 42, 30, settings["eye"]),
        (RIGHT_EYE, 42, 30, settings["eye"]),
        (NOSE, 38, 48, settings["nose"]),
        (MOUTH, 48, 28, settings["mouth"]),
        (LEFT_BROW, 45, 18, settings["brow"]),
        (RIGHT_BROW, 45, 18, settings["brow"])
    ]

    result = frame

    for indices, rx, ry, amount in features:
        if amount == 0:
            continue

        points = landmark_points(
            face_landmarks, indices, width, height
        )
        center = point_center(points)

        # 슬라이더 -25~25를 확대 배율로 변환합니다.
        scale = 1.0 + amount / 100.0

        result = warp_local(
            result, center, rx, ry, scale
        )

    return result


# ---------------------------------------------------------
# 7-1. 얼굴 높이 조절
# ---------------------------------------------------------

def warp_face_height(frame, center, radius_x, radius_y, amount):
    """얼굴 중심을 기준으로 세로 방향만 부드럽게 조절합니다."""
    height, width = frame.shape[:2]

    map_x, map_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    cx, cy = center
    dx = map_x - cx
    dy = map_y - cy

    weight = np.exp(
        -(dx ** 2) / (2 * max(radius_x, 1) ** 2)
        -(dy ** 2) / (2 * max(radius_y, 1) ** 2)
    )

    # 양수는 얼굴 높이 축소, 음수는 얼굴 높이 확대 방향입니다.
    strength = float(np.clip(amount, -0.25, 0.25))
    map_y = map_y + dy * strength * weight

    return cv2.remap(
        frame, map_x, map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )


# ---------------------------------------------------------
# 7-2. 메이크업 프리셋 합성
# ---------------------------------------------------------

LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95
]


def soft_ellipse_mask(shape, center, axes, angle=0):
    """경계가 부드러운 타원형 메이크업 마스크를 생성합니다."""
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        mask, center,
        (max(1, int(axes[0])), max(1, int(axes[1]))),
        angle, 0, 360, 255, -1
    )
    # 블러 커널은 홀수여야 하며, 얼굴 크기에 맞춰 조절합니다.
    blur_size = max(3, (min(width, height) // 35) | 1)
    return cv2.GaussianBlur(mask, (blur_size, blur_size), 0)


def blend_makeup_color(frame, mask, color, strength):
    """BGR 색상을 마스크 영역에 반투명하게 합성합니다."""
    alpha = (mask.astype(np.float32) / 255.0) * strength
    alpha = alpha[:, :, None]
    color_layer = np.full_like(frame, color, dtype=np.uint8)
    result = (
        frame.astype(np.float32) * (1.0 - alpha)
        + color_layer.astype(np.float32) * alpha
    )
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_makeup(frame, face_landmarks, width, height, mode, strength):
    """얼굴 랜드마크를 기준으로 아이섀도·블러셔·립 컬러를 합성합니다."""
    if mode == "None" or strength <= 0:
        return frame

    # 색상은 OpenCV BGR 순서이며, 강도는 프리셋별로 다르게 설정합니다.
    presets = {
        "Natural": {
            "eye": (145, 155, 175), "cheek": (135, 155, 215),
            "lip": (115, 125, 185), "eye_a": 0.10, "cheek_a": 0.15, "lip_a": 0.22
        },
        "Glam": {
            "eye": (75, 105, 155), "cheek": (105, 125, 195),
            "lip": (85, 75, 155), "eye_a": 0.34, "cheek_a": 0.28, "lip_a": 0.48
        },
        "Latte": {
            "eye": (90, 125, 165), "cheek": (105, 135, 190),
            "lip": (95, 115, 155), "eye_a": 0.27, "cheek_a": 0.24, "lip_a": 0.38
        },
        "Rose Romance": {
            "eye": (135, 120, 170), "cheek": (145, 125, 215),
            "lip": (105, 90, 190), "eye_a": 0.20, "cheek_a": 0.34, "lip_a": 0.42
        },
        "Soft Smoky": {
            "eye": (65, 75, 105), "cheek": (115, 115, 165),
            "lip": (75, 70, 145), "eye_a": 0.38, "cheek_a": 0.18, "lip_a": 0.46
        }
    }

    preset = presets.get(mode, presets["Natural"])
    level = float(np.clip(strength / 100.0, 0.0, 1.0))
    result = frame.copy()

    # 얼굴 윤곽을 기준으로 각 부위의 크기와 위치를 계산합니다.
    oval = landmark_points(face_landmarks, FACE_OVAL, width, height)
    _, _, face_w, face_h = cv2.boundingRect(oval)

    # 눈 중심 위쪽에 얇고 넓은 타원 마스크를 만들어 눈두덩 음영을 표현합니다.
    for eye_indices in (LEFT_EYE, RIGHT_EYE):
        eye_points = landmark_points(
            face_landmarks, eye_indices, width, height
        )
        eye_center = point_center(eye_points)
        shadow_center = (eye_center[0], int(eye_center[1] - face_h * 0.025))
        eye_mask = soft_ellipse_mask(
            frame.shape, shadow_center,
            (face_w * 0.075, face_h * 0.045)
        )
        result = blend_makeup_color(
            result, eye_mask, preset["eye"], preset["eye_a"] * level
        )

    for cheek_indices in (LEFT_CHEEK, RIGHT_CHEEK):
        cheek_points = landmark_points(face_landmarks, cheek_indices, width, height)
        cheek_center = point_center(cheek_points)
        radius = max(1, int(face_w * 0.09))
        cheek_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.circle(cheek_mask, cheek_center, radius, 255, -1)
        cheek_mask = cv2.GaussianBlur(
            cheek_mask, (0, 0), max(radius * 0.55, 1.0)
        )
        result = blend_makeup_color(
            result, cheek_mask, preset["cheek"], preset["cheek_a"] * level
        )

    # 입술은 Face Mesh의 입술 윤곽으로 마스크를 만들어 부드럽게 색을 입힙니다.
    lip_points = landmark_points(face_landmarks, LIPS, width, height)
    lip_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(lip_mask, [lip_points], 255)
    lip_mask = cv2.GaussianBlur(lip_mask, (9, 9), 0)
    result = blend_makeup_color(
        result, lip_mask, preset["lip"], preset["lip_a"] * level
    )

    return result


# ---------------------------------------------------------
# 8. Tkinter 뷰티 카메라 GUI
# ---------------------------------------------------------

class BeautyCamera:
    capture_size = (640, 480)
    target_fps = None
    segmentation_model_path = None

    def __init__(self, root):
        self.root = root
        self.root.title("Beauty Camera - 컨트롤러")
        self.root.geometry("340x850")

        self.running = True
        self.photo = None
        self.original_photo = None
        self.mask_photo = None
        self.last_frame = None
        self.last_skin_mask = None
        self.last_segmentation_timestamp = 0
        self.fps = 0.0
        self.previous_time = time.perf_counter()
        self.show_fps = True
        self.original_visible = True
        self.result_visible = True
        self.mask_visible = True

        # 효과 설정값을 저장합니다.
        self.settings = {
            "skin": tk.DoubleVar(value=35),
            "brightness": tk.DoubleVar(value=5),
            "saturation": tk.DoubleVar(value=110),
            "warmth": tk.DoubleVar(value=5),
            "face": tk.DoubleVar(value=8),
            "eye": tk.DoubleVar(value=10),
            "nose": tk.DoubleVar(value=0),
            "mouth": tk.DoubleVar(value=0),
            "brow": tk.DoubleVar(value=0),
            "face_height": tk.DoubleVar(value=0),
            "makeup_strength": tk.DoubleVar(value=70)
        }

        # 메이크업 프리셋은 콤보박스에서 선택합니다.
        self.makeup_mode = tk.StringVar(value="Natural")

        # MediaPipe 얼굴 랜드마크 검출기를 생성합니다.
        self.segmenter = create_skin_segmenter(self.segmentation_model_path)
        try:
            self.face_landmarker = create_face_landmarker()
        except Exception:
            self.segmenter.close()
            raise

        # 웹캠을 연결합니다.
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.cap.release()
            self.face_landmarker.close()
            self.segmenter.close()
            raise RuntimeError("웹캠 연결에 실패했습니다.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_size[1])
        if self.target_fps is not None:
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self.build_ui()

        # GUI 종료 이벤트를 등록합니다.
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # 첫 프레임 업데이트를 예약합니다.
        self.update_frame()

    def build_ui(self):
        self.original_window = tk.Toplevel(self.root)
        self.original_window.title("원본 캠")
        self.original_window.protocol("WM_DELETE_WINDOW", self.toggle_original)
        self.original_label = ttk.Label(self.original_window)
        self.original_label.pack()

        self.result_window = tk.Toplevel(self.root)
        self.result_window.title("보정 캠")
        self.result_window.protocol("WM_DELETE_WINDOW", self.toggle_result)
        self.video_label = ttk.Label(self.result_window)
        self.video_label.pack()

        self.mask_window = tk.Toplevel(self.root)
        self.mask_window.title("Face Skin Mask")
        self.mask_window.protocol("WM_DELETE_WINDOW", self.toggle_skin_mask)
        self.mask_label = ttk.Label(self.mask_window)
        self.mask_label.pack()

        canvas = tk.Canvas(self.root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        panel = ttk.Frame(canvas, padding=10)
        panel_id = canvas.create_window((0, 0), window=panel, anchor=tk.NW)
        panel.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(panel_id, width=event.width))

        ttk.Label(
            panel,
            text="BEAUTY CAMERA",
            font=("Arial", 16, "bold")
        ).pack(pady=10)

        self.add_slider(
            panel, "피부 보정", "skin", 0, 300
        )
        self.add_slider(
            panel, "밝기", "brightness", -50, 50
        )
        self.add_slider(
            panel, "채도", "saturation", 0, 200
        )
        self.add_slider(
            panel, "웜톤", "warmth", -30, 30
        )

        ttk.Label(panel, text="메이크업 스타일").pack(
            anchor=tk.W, pady=(10, 0)
        )
        makeup_box = ttk.Combobox(
            panel,
            textvariable=self.makeup_mode,
            values=["None", "Natural", "Glam", "Latte", "Rose Romance", "Soft Smoky"],
            state="readonly",
            width=25
        )
        makeup_box.pack(fill=tk.X, pady=(2, 4))
        self.add_slider(
            panel, "메이크업 강도", "makeup_strength", 0, 100
        )

        self.add_slider(
            panel, "얼굴 폭", "face", -25, 25
        )
        self.add_slider(
            panel, "얼굴 높이", "face_height", -25, 25
        )
        self.add_slider(
            panel, "눈 크기", "eye", -25, 25
        )
        self.add_slider(
            panel, "코 크기", "nose", -25, 25
        )
        self.add_slider(
            panel, "입 크기", "mouth", -25, 25
        )
        self.add_slider(
            panel, "눈썹 크기", "brow", -25, 25
        )

        self.fps_button = ttk.Button(panel, text="FPS 숨기기", command=self.toggle_fps)
        self.fps_button.pack(fill=tk.X, pady=3)
        self.original_button = ttk.Button(
            panel, text="원본 캠 숨기기", command=self.toggle_original
        )
        self.original_button.pack(fill=tk.X, pady=3)
        self.result_button = ttk.Button(
            panel, text="보정 캠 숨기기", command=self.toggle_result
        )
        self.result_button.pack(fill=tk.X, pady=3)

        self.mask_button = ttk.Button(
            panel, text="피부 마스크 숨기기", command=self.toggle_skin_mask
        )
        self.mask_button.pack(fill=tk.X, pady=3)

        ttk.Button(
            panel,
            text="초기화",
            command=self.reset_settings
        ).pack(fill=tk.X, pady=5)

        ttk.Button(
            panel,
            text="사진 저장",
            command=self.save_image
        ).pack(fill=tk.X, pady=5)

        ttk.Button(
            panel,
            text="종료",
            command=self.close
        ).pack(fill=tk.X, pady=5)

        self.status_label = ttk.Label(
            panel, text=""
        )
        self.status_label.pack(pady=10)

    def toggle_fps(self):
        self.show_fps = not self.show_fps
        self.fps_button.configure(text="FPS 숨기기" if self.show_fps else "FPS 표시")

    def toggle_original(self):
        self.original_visible = not self.original_visible
        if self.original_visible:
            self.original_window.deiconify()
        else:
            self.original_window.withdraw()
        self.original_button.configure(
            text="원본 캠 숨기기" if self.original_visible else "원본 캠 표시"
        )

    def toggle_result(self):
        self.result_visible = not self.result_visible
        if self.result_visible:
            self.result_window.deiconify()
        else:
            self.result_window.withdraw()
        self.result_button.configure(
            text="보정 캠 숨기기" if self.result_visible else "보정 캠 표시"
        )

    def toggle_skin_mask(self):
        self.mask_visible = not self.mask_visible
        if self.mask_visible:
            self.mask_window.deiconify()
        else:
            self.mask_window.withdraw()
        self.mask_button.configure(
            text="피부 마스크 숨기기" if self.mask_visible else "피부 마스크 표시"
        )

    def add_slider(self, parent, title, key, minimum, maximum):
        ttk.Label(parent, text=title).pack(
            anchor=tk.W, pady=(8, 0)
        )

        slider = ttk.Scale(
            parent,
            from_=minimum,
            to=maximum,
            variable=self.settings[key],
            orient=tk.HORIZONTAL,
            length=230
        )
        slider.pack(fill=tk.X)

    def reset_settings(self):
        defaults = {
            "skin": 35,
            "brightness": 5,
            "saturation": 110,
            "warmth": 5,
            "face": 8,
            "face_height": 0,
            "makeup_strength": 70,
            "eye": 10,
            "nose": 0,
            "mouth": 0,
            "brow": 0
        }

        for key, value in defaults.items():
            self.settings[key].set(value)

        self.makeup_mode.set("Natural")

    def segment_skin(self, frame, face_landmarks, inference_frame=None):
        source = frame if inference_frame is None else inference_frame
        rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(
            int(time.perf_counter() * 1000),
            self.last_segmentation_timestamp + 1
        )
        self.last_segmentation_timestamp = timestamp_ms
        segmentation = self.segmenter.segment_for_video(mp_image, timestamp_ms)
        if not segmentation.confidence_masks:
            raise RuntimeError("Selfie Segmenter 모델에 사람 영역 확률맵이 없습니다.")
        return create_face_skin_mask(
            frame, face_landmarks,
            segmentation.confidence_masks[0].numpy_view().squeeze()
        )

    def process_frame(self, frame):
        # 매 프레임 원본을 복사해 누적 변형을 방지합니다.
        result = frame.copy()
        height, width = result.shape[:2]
        detection = self.face_landmarker.detect(result)
        self.last_skin_mask = np.zeros((height, width), dtype=np.uint8)

        if detection.face_landmarks:
            face_landmarks = detection.face_landmarks[0]
            oval, (x, y, w, h) = face_geometry(
                face_landmarks, width, height
            )
            center = (x + w // 2, y + h // 2)

            self.last_skin_mask = self.segment_skin(frame, face_landmarks)
            result = smooth_skin(
                result, self.last_skin_mask, self.settings["skin"].get()
            )

            # 2) 톤 보정
            result = adjust_tone(
                result,
                self.settings["brightness"].get(),
                self.settings["saturation"].get() / 100.0,
                self.settings["warmth"].get()
            )

            # 3) 메이크업 프리셋
            result = apply_makeup(
                result, face_landmarks, width, height,
                self.makeup_mode.get(),
                self.settings["makeup_strength"].get()
            )

            # 4) 얼굴 높이 조절
            height_amount = self.settings["face_height"].get() / 100.0
            if height_amount != 0:
                result = warp_face_height(
                    result, center, max(w * 0.60, 1),
                    max(h * 0.60, 1), height_amount
                )

            # 5) 얼굴 폭 조절
            face_amount = self.settings["face"].get() / 100.0
            if face_amount != 0:
                result = warp_face_width(
                    result, center, max(w * 0.65, 1), face_amount
                )

            # 6) 눈·코·입·눈썹 조절
            feature_settings = {
                "eye": self.settings["eye"].get(),
                "nose": self.settings["nose"].get(),
                "mouth": self.settings["mouth"].get(),
                "brow": self.settings["brow"].get()
            }
            result = apply_feature_warp(
                result, face_landmarks, width, height, feature_settings
            )

        return result

    def update_frame(self):
        if not self.running:
            return

        started = time.perf_counter()
        ret, frame = self.cap.read()

        if ret:
            # 거울 모드로 표시합니다.
            frame = cv2.flip(frame, 1)

            # 실시간 보정 효과를 적용합니다.
            output = self.process_frame(frame)

            self.last_frame = output.copy()

            # FPS를 계산합니다.
            now = time.perf_counter()
            elapsed = now - self.previous_time

            if elapsed > 0:
                self.fps = 1.0 / elapsed

            self.previous_time = now

            if self.original_visible:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.original_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.original_label.configure(image=self.original_photo)

            if self.mask_visible:
                mask_rgb = cv2.cvtColor(
                    self.last_skin_mask, cv2.COLOR_GRAY2RGB
                )
                self.mask_photo = ImageTk.PhotoImage(
                    Image.fromarray(mask_rgb)
                )
                self.mask_label.configure(image=self.mask_photo)

            if self.result_visible:
                if self.show_fps:
                    cv2.putText(
                        output,
                        f"FPS: {self.fps:.1f}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )
                rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.video_label.configure(image=self.photo)

        else:
            self.status_label.configure(text="웹캠 프레임을 읽을 수 없습니다.")
        delay = 15 if self.target_fps is None else max(
            1, round(1000 / self.target_fps - (time.perf_counter() - started) * 1000)
        )
        self.root.after(delay, self.update_frame)

    def save_image(self):
        if self.last_frame is not None:
            cv2.imwrite(
                "beauty_camera_result.png",
                self.last_frame
            )
            self.status_label.configure(
                text="사진 저장 완료"
            )

    def close(self):
        if not self.running:
            return

        self.running = False

        if self.cap is not None:
            self.cap.release()

        self.face_landmarker.close()
        self.segmenter.close()
        self.root.destroy()


# ---------------------------------------------------------
# 9. 프로그램 시작
# ---------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = BeautyCamera(root)
    root.mainloop()