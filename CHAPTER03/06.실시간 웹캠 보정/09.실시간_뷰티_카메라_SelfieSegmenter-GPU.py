"""Selfie Segmenter + OpenGL GPU 뷰티 카메라.

실행 (저장소 루트 PowerShell):
  .\\CHAPTER03\\.venv\\Scripts\\python.exe "CHAPTER03\\06.실시간 웹캠 보정\\09.실시간_뷰티_카메라_SelfieSegmenter-GPU.py"

moderngl>=5.10,<6 및 OpenGL 3.3 이상이 필요합니다.
models 폴더에 face_landmarker.task와 selfie_segmenter.tflite가 필요합니다.
Windows의 MediaPipe 추론은 CPU, 피부 보정/톤/메이크업/워핑은 GPU에서 실행합니다.
720p, 최대 30 FPS를 요청하며 실제 속도는 하드웨어 및 창 표시 비용에 따라 다릅니다.
Selfie Segmenter는 피부가 아닌 사람 영역을 검출하므로 머리카락이 마스크에 포함될 수 있습니다.
"""

from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import cv2
import mediapipe as mp
import moderngl
import numpy as np
from PIL import Image, ImageTk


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

LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95
]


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
        self.landmarker = (
            mp.tasks.vision.FaceLandmarker.create_from_options(options)
        )
        self.last_timestamp_ms = -1

    def detect(self, frame_bgr):
        """BGR 프레임을 분석하고 검출 결과를 반환합니다."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000
        timestamp_ms = max(timestamp_ms, self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms

        return self.landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def create_face_landmarker(
    model_path=None
):
    return FaceLandmarkerVideo(model_path)


def create_skin_segmenter(model_path=None):
    if model_path is None:
        script_dir = Path(__file__).resolve().parent
        model_path = script_dir / "models" / "selfie_segmenter.tflite"
        if not model_path.is_file():
            model_path = script_dir / "selfie_segmenter.tflite"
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


VERTEX_SHADER = """
#version 330
in vec2 position;
out vec2 uv;
void main() {
    uv = position * 0.5 + 0.5;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""


FRAGMENT_SHADER = """
#version 330
uniform sampler2D image;
uniform sampler2D masks;
uniform vec2 size;
uniform vec2 face_center;
uniform vec2 face_size;
uniform float face_width;
uniform float face_height;
uniform vec2 centers[6];
uniform vec2 radii[6];
uniform float amounts[6];
uniform float skin;
uniform bool segmentation_mask;
uniform float brightness;
uniform float saturation;
uniform float warmth;
uniform vec3 eye_color;
uniform vec3 cheek_color;
uniform vec3 lip_color;
uniform vec3 makeup_alpha;
uniform vec2 cheeks[2];
in vec2 uv;
out vec4 output_color;

vec2 local_warp(vec2 p, vec2 center, vec2 radius, float amount) {
    vec2 d = p - center;
    float weight = max(1.0 - dot(d / radius, d / radius), 0.0);
    return center + d / (1.0 + amount * weight * weight);
}

vec3 bgr_to_hsv(vec3 c) {
    vec3 rgb = c.bgr;
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(rgb.bg, K.wz), vec4(rgb.gb, K.xy), step(rgb.b, rgb.g));
    vec4 q = mix(vec4(p.xyw, rgb.r), vec4(rgb.r, p.yzx), step(p.x, rgb.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)),
                d / (q.x + 1e-10), q.x);
}

vec3 hsv_to_bgr(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    vec3 rgb = c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
    return rgb.bgr;
}

float ellipse(vec2 p, vec2 center, vec2 radius) {
    vec2 d = (p - center) / max(radius, vec2(1.0));
    return 1.0 - smoothstep(0.25, 1.0, dot(d, d));
}

void main() {
    vec2 p = uv * size - 0.5;
    for (int i = 5; i >= 0; --i) {
        p = local_warp(p, centers[i], radii[i], amounts[i]);
    }
    vec2 d = p - face_center;
    float width_radius = max(face_size.x * 0.65, 1.0);
    p.x += d.x * face_width * exp(-dot(d, d) / (2.0 * width_radius * width_radius));
    d = p - face_center;
    vec2 height_radius = max(face_size * 0.60, vec2(1.0));
    p.y += d.y * face_height * exp(-0.5 * dot(d / height_radius, d / height_radius));
    vec2 coord = (p + 0.5) / size;
    vec3 original = texture(image, coord).rgb;
    vec2 mask = texture(masks, coord).rg;

    // A compact edge-aware filter retains facial detail and runs at capture resolution.
    vec3 sum = original * 4.0;
    float weight_sum = 4.0;
    float radius = 2.0 + min(skin, 3.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            vec3 sample_color = texture(image, coord + vec2(x, y) * radius / size).rgb;
            vec3 diff = sample_color - original;
            float w = exp(-dot(diff, diff) * 32.0);
            sum += sample_color * w;
            weight_sum += w;
        }
    }
    float y = dot(original, vec3(0.114, 0.587, 0.299));
    float cr = (original.b - y) * 0.713 + 0.5;
    float cb = (original.r - y) * 0.564 + 0.5;
    float skin_color = step(133.0 / 255.0, cr) * step(cr, 173.0 / 255.0)
                     * step(77.0 / 255.0, cb) * step(cb, 127.0 / 255.0);
    if (segmentation_mask) skin_color = 1.0;
    vec3 color = mix(original, sum / weight_sum, mask.r * skin_color * min(skin, 1.0));
    vec3 hsv = bgr_to_hsv(color);
    hsv.y = clamp(hsv.y * saturation, 0.0, 1.0);
    hsv.z = clamp(hsv.z + brightness, 0.0, 1.0);
    color = clamp(hsv_to_bgr(hsv) + vec3(-warmth, 0.0, warmth), 0.0, 1.0);
    float eyes = max(ellipse(p, centers[0] - vec2(0, face_size.y * 0.025),
                             face_size * vec2(0.075, 0.045)),
                     ellipse(p, centers[1] - vec2(0, face_size.y * 0.025),
                             face_size * vec2(0.075, 0.045)));
    float blush = max(ellipse(p, cheeks[0], face_size.xx * 0.09),
                      ellipse(p, cheeks[1], face_size.xx * 0.09));
    color = mix(color, eye_color, eyes * makeup_alpha.x);
    color = mix(color, cheek_color, blush * makeup_alpha.y);
    color = mix(color, lip_color, mask.g * makeup_alpha.z);
    output_color = vec4(color, 1.0);
}
"""


PRESETS = {
    "None": ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)),
    "Natural": ((145, 155, 175), (135, 155, 215), (115, 125, 185), (.10, .15, .22)),
    "Glam": ((75, 105, 155), (105, 125, 195), (85, 75, 155), (.34, .28, .48)),
    "Latte": ((90, 125, 165), (105, 135, 190), (95, 115, 155), (.27, .24, .38)),
    "Rose Romance": ((135, 120, 170), (145, 125, 215), (105, 90, 190), (.20, .34, .42)),
    "Soft Smoky": ((65, 75, 105), (115, 115, 165), (75, 70, 145), (.38, .18, .46)),
}


def build_masks(landmarks, width, height):
    mask = np.zeros((height, width, 2), dtype=np.uint8)
    skin = np.zeros((height, width), dtype=np.uint8)
    lips = np.zeros_like(skin)
    cv2.fillPoly(skin, [landmark_points(landmarks, FACE_OVAL, width, height)], 255)
    excluded = np.zeros_like(skin)
    for indices in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR, LIPS + [78]):
        points = landmark_points(landmarks, indices, width, height)
        cv2.fillConvexPoly(excluded, cv2.convexHull(points), 255)
    excluded = cv2.dilate(excluded, np.ones((9, 9), np.uint8))
    skin[excluded != 0] = 0
    cv2.fillPoly(lips, [landmark_points(landmarks, LIPS, width, height)], 255)
    mask[:, :, 0] = cv2.GaussianBlur(skin, (11, 11), 0)
    mask[:, :, 1] = cv2.GaussianBlur(lips, (9, 9), 0)
    return mask


class GPURenderer:
    def __init__(self):
        self.ctx = moderngl.create_standalone_context(require=330)
        renderer = self.ctx.info.get("GL_RENDERER", "unknown")
        if any(name in renderer.lower() for name in
               ("llvmpipe", "softpipe", "software", "gdi generic", "basic render", "swiftshader")):
            self.ctx.release()
            raise RuntimeError(f"GPU OpenGL 드라이버가 필요합니다: {renderer}")
        self.program = self.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        vertices = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.buffer = self.ctx.buffer(vertices.tobytes())
        self.vao = self.ctx.simple_vertex_array(self.program, self.buffer, "position")
        self.program["image"].value = 0
        self.program["masks"].value = 1
        self.size = None
        self.renderer = renderer

    def resize(self, width, height):
        if self.size == (width, height):
            return
        if self.size is not None:
            self.framebuffer.release()
            self.image.release()
            self.masks.release()
            self.output.release()
        self.size = (width, height)
        self.image = self.ctx.texture(self.size, 3, alignment=1)
        self.masks = self.ctx.texture(self.size, 2, alignment=1)
        self.output = self.ctx.texture(self.size, 4)
        for texture in (self.image, self.masks):
            texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
            texture.repeat_x = False
            texture.repeat_y = False
        self.framebuffer = self.ctx.framebuffer(color_attachments=[self.output])

    def render(self, frame, landmarks, settings, makeup, skin_mask=None):
        height, width = frame.shape[:2]
        if skin_mask is not None and (
                skin_mask.shape != (height, width) or skin_mask.dtype != np.uint8):
            raise ValueError("skin_mask must be uint8 with the same height and width as frame")
        self.resize(width, height)
        self.image.write(np.ascontiguousarray(frame).tobytes(), alignment=1)
        masks = build_masks(landmarks, width, height)
        if skin_mask is not None:
            masks[:, :, 0] = skin_mask
        self.masks.write(masks.tobytes(), alignment=1)
        self.image.use(0)
        self.masks.use(1)
        _, (x, y, w, h) = face_geometry(landmarks, width, height)
        feature_indices = (LEFT_EYE, RIGHT_EYE, NOSE,
                           MOUTH, LEFT_BROW, RIGHT_BROW)
        centers = [point_center(landmark_points(landmarks, idx, width, height))
                   for idx in feature_indices]
        cheeks = [point_center(landmark_points(landmarks, idx, width, height))
                  for idx in (LEFT_CHEEK, RIGHT_CHEEK)]
        colors = PRESETS[makeup]
        uniforms = {
            "size": (width, height), "face_center": (x + w // 2, y + h // 2),
            "face_size": (w, h), "face_width": settings["face"] / 100,
            "face_height": settings["face_height"] / 100,
            "skin": settings["skin"] / 100, "brightness": settings["brightness"] / 255,
            "segmentation_mask": skin_mask is not None,
            "saturation": settings["saturation"] / 100, "warmth": settings["warmth"] / 255,
            "eye_color": tuple(c / 255 for c in colors[0]),
            "cheek_color": tuple(c / 255 for c in colors[1]),
            "lip_color": tuple(c / 255 for c in colors[2]),
            "makeup_alpha": tuple(a * settings["makeup_strength"] / 100 for a in colors[3]),
        }
        for name, value in uniforms.items():
            self.program[name].value = value
        self.program["centers"].write(np.asarray(centers, dtype="f4").tobytes())
        self.program["cheeks"].write(np.asarray(cheeks, dtype="f4").tobytes())
        scale = min(width / 640, height / 480)
        self.program["radii"].write((np.asarray(
            [(42, 30), (42, 30), (38, 48), (48, 28), (45, 18), (45, 18)],
            dtype="f4") * scale).tobytes())
        self.program["amounts"].write(np.asarray(
            [settings[key] / 100 for key in ("eye", "eye", "nose", "mouth", "brow", "brow")],
            dtype="f4").tobytes())
        self.framebuffer.use()
        self.ctx.viewport = (0, 0, width, height)
        self.vao.render(moderngl.TRIANGLE_STRIP)
        return np.frombuffer(self.framebuffer.read(components=3, alignment=1),
                             dtype=np.uint8).reshape(height, width, 3).copy()

    def close(self):
        if self.size is not None:
            self.framebuffer.release()
            self.image.release()
            self.masks.release()
            self.output.release()
        self.vao.release()
        self.buffer.release()
        self.program.release()
        self.ctx.release()


class GPUBeautyCamera(BeautyCamera):
    capture_size = (1280, 720)
    target_fps = 30
    segmentation_model_path = Path(__file__).resolve().parent / "models" / "selfie_segmenter.tflite"

    def __init__(self, root):
        self.gpu = GPURenderer()
        try:
            super().__init__(root)
        except Exception:
            self.gpu.close()
            raise
        self.root.title(f"Selfie Segmenter GPU - {self.gpu.renderer}")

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

        confidence = segmentation.confidence_masks[0].numpy_view().squeeze()
        return create_face_skin_mask(frame, face_landmarks, confidence)

    def process_frame(self, frame):
        height, width = frame.shape[:2]
        self.last_skin_mask = np.zeros((height, width), dtype=np.uint8)
        detection_frame = frame
        if width > 640:
            detection_frame = cv2.resize(
                frame, (640, max(1, round(height * 640 / width))),
                interpolation=cv2.INTER_AREA
            )
        detection = self.face_landmarker.detect(detection_frame)
        if not detection.face_landmarks:
            return frame.copy()
        landmarks = detection.face_landmarks[0]
        self.last_skin_mask = self.segment_skin(frame, landmarks, detection_frame)
        settings = {key: value.get() for key, value in self.settings.items()}
        return self.gpu.render(
            frame, landmarks, settings, self.makeup_mode.get(),
            skin_mask=self.last_skin_mask
        )

    def close(self):
        if self.running:
            self.gpu.close()
        super().close()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        app = GPUBeautyCamera(root)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
