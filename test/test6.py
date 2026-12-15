import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
# import time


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
NOSE = [1, 2, 98, 327, 168]
MOUTH = [61, 291, 13, 14]

LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [300, 293, 334, 296, 336]

LEFT_EYE_CONTOUR = [
    33, 160, 158, 133, 153, 144
]
RIGHT_EYE_CONTOUR = [
    362, 385, 387, 263, 373, 380
]
OUTER_LIPS = [
    61, 40, 37, 0, 267, 270, 291,
    321, 314, 17, 84, 91
]
INNER_LIPS = [
    78, 81, 13, 311, 308, 402, 14, 178
]
LEFT_CHEEK = [50, 101, 205, 187, 123]
RIGHT_CHEEK = [280, 330, 425, 411, 352]
MAKEUP_MODES = ("끄기", "내추럴", "글램")


# ---------------------------------------------------------
# 2. 랜드마크 좌표 계산
# ---------------------------------------------------------

def landmark_points(face_landmarks, indices, width, height):
    points = []

    for index in indices:
        point = face_landmarks.landmark[index]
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
# 3. 피부 보정
# ---------------------------------------------------------

def feather_mask(mask, sigma):
    soft = cv2.GaussianBlur(
        mask.astype(np.float32) / 255.0, (0, 0), sigma
    )
    return soft * (mask > 0)


def build_skin_mask(frame, face_landmarks):
    height, width = frame.shape[:2]
    oval, (_, _, face_width, _) = face_geometry(
        face_landmarks, width, height
    )
    top, chin = landmark_points(
        face_landmarks, [10, 152], width, height
    ).astype(np.float32)
    up = top - chin
    face_height = max(float(np.linalg.norm(up)), 1.0)
    up /= face_height

    # Face Mesh 윤곽 위쪽을 머리 기울기에 맞춰 헤어라인 방향으로 확장합니다.
    expanded = oval.astype(np.float32)
    depth = (top - expanded) @ up
    weights = np.clip(1.0 - depth / (face_height * 0.35), 0.0, 1.0)
    expanded += weights[:, None] * up * face_height * 0.14

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(expanded).astype(np.int32)], 255)
    protected = np.zeros_like(mask)
    for indices in (
        LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR,
        LEFT_BROW, RIGHT_BROW, OUTER_LIPS, [98, 97, 2, 326, 327]
    ):
        points = landmark_points(face_landmarks, indices, width, height)
        cv2.fillPoly(protected, [cv2.convexHull(points)], 255)
    margin = max(1, round(face_width * 0.012))
    protected = cv2.dilate(
        protected,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)
        )
    )
    mask[protected > 0] = 0

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    samples = np.zeros_like(mask)
    for indices in (LEFT_CHEEK, RIGHT_CHEEK):
        cv2.fillPoly(
            samples,
            [landmark_points(face_landmarks, indices, width, height)], 255
        )
    cheek_pixels = lab[(samples > 0) & (mask > 0)]
    if len(cheek_pixels) == 0:
        # 화면 가장자리에서 볼이 가려지면 보이는 얼굴 피부로 추정합니다.
        cheek_pixels = lab[mask > 0]
    if len(cheek_pixels) == 0:
        return mask.astype(np.float32)

    reference = np.median(cheek_pixels, axis=0)
    spread = np.percentile(
        np.linalg.norm(cheek_pixels[:, 1:] - reference[1:], axis=1), 80
    )
    chroma_distance = np.linalg.norm(lab[:, :, 1:] - reference[1:], axis=2)
    chroma_weight = np.exp(
        -0.5 * (chroma_distance / max(18.0, float(spread) * 2.0)) ** 2
    )
    # 고정 피부색 임계값 대신 얼굴별 상대 밝기로 어두운 머리카락을 억제합니다.
    light_weight = np.clip(
        (lab[:, :, 0] - reference[0] * 0.25)
        / max(float(reference[0]) * 0.40, 1.0), 0.0, 1.0
    )
    return (
        feather_mask(mask, max(face_width * 0.012, 0.8))
        * chroma_weight * light_weight
    )


def smooth_skin(frame, skin_mask, strength):
    if strength <= 0 or not np.any(skin_mask):
        return frame

    filtered = cv2.bilateralFilter(frame, 9, 45, 45)
    lab = cv2.cvtColor(filtered, cv2.COLOR_BGR2LAB).astype(np.float32)
    luminance = lab[:, :, 0]
    sigma = max(np.sqrt(np.count_nonzero(skin_mask > 0.1)) * 0.06, 1.0)
    local_weight = cv2.GaussianBlur(skin_mask, (0, 0), sigma)
    local_light = cv2.GaussianBlur(
        luminance * skin_mask, (0, 0), sigma
    ) / np.maximum(local_weight, 1e-6)
    correction = np.clip(local_light - luminance, -16.0, 20.0) * 0.45
    lab[:, :, 0] = np.clip(
        luminance + correction + 12.0 * (1.0 - luminance / 255.0),
        0, 255
    )
    corrected = cv2.cvtColor(
        np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2BGR
    )
    alpha = (
        skin_mask * np.clip(strength / 100.0, 0.0, 1.0) * 0.85
    )[:, :, None]
    result = frame.astype(np.float32) * (1.0 - alpha) + corrected * alpha
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def apply_makeup(frame, face_landmarks, skin_mask, mode, strength):
    if mode not in MAKEUP_MODES:
        raise ValueError(f"지원하지 않는 메이크업 모드: {mode}")
    if mode == "끄기" or strength <= 0:
        return frame

    height, width = frame.shape[:2]
    _, (_, _, face_width, face_height) = face_geometry(
        face_landmarks, width, height
    )
    amount = float(np.clip(strength / 100.0, 0.0, 1.0))
    glam = mode == "글램"
    result = frame.astype(np.float32)

    def tint(mask, color, opacity):
        nonlocal result
        alpha = (mask * amount * opacity)[:, :, None]
        # 원래 명암을 남겨 립스틱과 블러셔의 평면적인 색칠 느낌을 줄입니다.
        light = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 255.0
        target = np.array(color, dtype=np.float32) * (
            0.55 + 0.65 * light[:, :, None]
        )
        result = result * (1.0 - alpha) + target * alpha

    blush = np.zeros((height, width), dtype=np.uint8)
    left, right = landmark_points(
        face_landmarks, [50, 280], width, height
    )
    angle = float(np.degrees(np.arctan2(
        float(right[1] - left[1]), float(right[0] - left[0])
    )))
    for center in (left, right):
        cv2.ellipse(
            blush, tuple(int(v) for v in center),
            (max(1, round(face_width * 0.12)),
             max(1, round(face_height * 0.055))),
            angle, 0, 360, 255, -1
        )
    blush_mask = cv2.GaussianBlur(
        blush.astype(np.float32) / 255.0, (0, 0),
        max(face_width * 0.035, 0.8)
    ) * skin_mask
    tint(blush_mask, (130, 110, 225) if glam else (150, 155, 225), 0.40)

    shadow = np.zeros_like(blush)
    for eye_indices, brow_indices in (
        ([33, 160, 158, 133], LEFT_BROW),
        ([362, 385, 387, 263], RIGHT_BROW)
    ):
        eye = landmark_points(face_landmarks, eye_indices, width, height)
        brow = landmark_points(face_landmarks, brow_indices, width, height)
        offset = (np.mean(brow, axis=0) - np.mean(eye, axis=0)) * 0.45
        lifted = np.rint(eye + offset).astype(np.int32)
        cv2.fillPoly(shadow, [np.vstack((eye, lifted[::-1]))], 255)
    tint(
        feather_mask(shadow, max(face_width * 0.012, 0.8)) * skin_mask,
        (145, 85, 140) if glam else (135, 145, 175),
        0.45 if glam else 0.25
    )

    lips = np.zeros_like(blush)
    cv2.fillPoly(
        lips,
        [landmark_points(face_landmarks, OUTER_LIPS, width, height)], 255
    )
    cv2.fillPoly(
        lips,
        [landmark_points(face_landmarks, INNER_LIPS, width, height)], 0
    )
    tint(
        feather_mask(lips, max(face_width * 0.006, 0.6)),
        (85, 55, 205) if glam else (125, 125, 205),
        0.70 if glam else 0.45
    )
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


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
# 8. Tkinter 뷰티 카메라 GUI
# ---------------------------------------------------------

class BeautyCamera:
    def __init__(self, root):
        self.root = root
        self.root.title("ALOHA CLASS - Beauty Camera")
        self.root.geometry("1100x860")

        self.running = True
        self.photo = None
        self.last_frame = None
        # self.fps = 0.0
        # self.previous_time = time.perf_counter()
        self.makeup_mode = tk.StringVar(value="끄기")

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
            "makeup": tk.DoubleVar(value=50)
        }

        # MediaPipe 얼굴 검출기를 생성합니다.
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 웹캠을 연결합니다.
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("웹캠 연결에 실패했습니다.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.build_ui()

        # GUI 종료 이벤트를 등록합니다.
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # 첫 프레임 업데이트를 예약합니다.
        self.update_frame()

    def build_ui(self):
        # 좌측 영상 영역
        self.video_label = ttk.Label(self.root)
        self.video_label.pack(
            side=tk.LEFT, padx=10, pady=10
        )

        # 우측 설정 패널
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(
            side=tk.RIGHT, fill=tk.Y
        )

        ttk.Label(
            panel,
            text="BEAUTY CAMERA",
            font=("Arial", 16, "bold")
        ).pack(pady=10)

        self.add_slider(
            panel, "피부 보정", "skin", 0, 100
        )
        ttk.Label(panel, text="뷰티 메이크업 모드").pack(
            anchor=tk.W, pady=(8, 0)
        )
        ttk.Combobox(
            panel, textvariable=self.makeup_mode,
            values=MAKEUP_MODES, state="readonly", width=20
        ).pack(fill=tk.X)
        self.add_slider(
            panel, "메이크업 강도", "makeup", 0, 100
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
        self.add_slider(
            panel, "얼굴 폭", "face", -25, 25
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
            panel, text="준비 완료"
        )
        self.status_label.pack(pady=10)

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
            "eye": 10,
            "nose": 0,
            "mouth": 0,
            "brow": 0,
            "makeup": 50
        }

        for key, value in defaults.items():
            self.settings[key].set(value)
        self.makeup_mode.set("끄기")

    def process_frame(self, frame):
        # 매 프레임 원본을 복사해 누적 변형을 방지합니다.
        result = frame.copy()
        height, width = result.shape[:2]

        # 얼굴 검출은 RGB 입력을 사용합니다.
        rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        detection = self.face_mesh.process(rgb)

        if detection.multi_face_landmarks:
            face_landmarks = detection.multi_face_landmarks[0]

            # 얼굴 윤곽과 얼굴 중심을 계산합니다.
            _, (x, y, w, h) = face_geometry(
                face_landmarks, width, height
            )

            center = (x + w // 2, y + h // 2)

            # 1) 피부 보정
            skin_mask = build_skin_mask(result, face_landmarks)
            result = smooth_skin(
                result, skin_mask,
                self.settings["skin"].get()
            )

            # 2) 톤 보정
            result = adjust_tone(
                result,
                self.settings["brightness"].get(),
                self.settings["saturation"].get() / 100.0,
                self.settings["warmth"].get()
            )

            # 메이크업도 워핑 전에 적용해 얼굴 변형을 함께 따라가게 합니다.
            result = apply_makeup(
                result, face_landmarks, skin_mask,
                self.makeup_mode.get(), self.settings["makeup"].get()
            )

            # 3) 얼굴 폭 조절
            face_amount = self.settings["face"].get() / 100.0

            if face_amount != 0:
                result = warp_face_width(
                    result,
                    center,
                    max(w * 0.65, 1),
                    face_amount
                )

            # 4) 눈·코·입·눈썹 조절
            feature_settings = {
                "eye": self.settings["eye"].get(),
                "nose": self.settings["nose"].get(),
                "mouth": self.settings["mouth"].get(),
                "brow": self.settings["brow"].get()
            }

            result = apply_feature_warp(
                result,
                face_landmarks,
                width,
                height,
                feature_settings
            )

        return result

    def update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()

        if ret:
            # 거울 모드로 표시합니다.
            frame = cv2.flip(frame, 1)

            # 실시간 보정 효과를 적용합니다.
            output = self.process_frame(frame)

            self.last_frame = output.copy()

            # now = time.perf_counter()
            # elapsed = now - self.previous_time
            # if elapsed > 0:
            #     self.fps = 1.0 / elapsed
            # self.previous_time = now
            # cv2.putText(
            #     output, f"FPS: {self.fps:.1f}", (15, 30),
            #     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            # )

            # OpenCV BGR 이미지를 Tkinter용 RGB로 변환합니다.
            rgb = cv2.cvtColor(
                output, cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(rgb)
            self.photo = ImageTk.PhotoImage(image)

            # Label에 이미지를 표시합니다.
            self.video_label.configure(
                image=self.photo
            )

            # self.status_label.configure(text=f"FPS: {self.fps:.1f}")

        # 약 15ms 후 다음 프레임을 처리합니다.
        self.root.after(15, self.update_frame)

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

        self.face_mesh.close()
        self.root.destroy()


# ---------------------------------------------------------
# 9. 프로그램 시작
# ---------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = BeautyCamera(root)
    root.mainloop()