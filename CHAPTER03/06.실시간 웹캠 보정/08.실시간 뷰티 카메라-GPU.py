"""GPU 뷰티 카메라: OpenGL 3.3 이상, moderngl 및 기존 MediaPipe 모델이 필요합니다.

설치: python -m pip install -r CHAPTER03\\requirements.txt
실행: python "CHAPTER03\\07.실시간 웹캠 보정\\08.실시간 뷰티 카메라-GPU.py"

웹캠에 1280x720, 30 FPS를 요청합니다. 실제 해상도와 FPS는 장치에 따라 다릅니다.
MediaPipe 얼굴 검출은 CPU에서, 영상 보정은 OpenGL GPU 셰이더에서 실행합니다.
기존 프로그램과 같은 models\\face_landmarker.task 모델 파일이 필요합니다.
"""

import importlib.util
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk


_source_path = Path(__file__).with_name("08.실시간 뷰티 카메라.py")
_spec = importlib.util.spec_from_file_location("beauty_camera_original", _source_path)
beauty = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(beauty)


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
    cv2.fillPoly(skin, [beauty.landmark_points(landmarks, beauty.FACE_OVAL, width, height)], 255)
    excluded = np.zeros_like(skin)
    for indices in (beauty.LEFT_EYE_CONTOUR, beauty.RIGHT_EYE_CONTOUR, beauty.LIPS + [78]):
        points = beauty.landmark_points(landmarks, indices, width, height)
        cv2.fillConvexPoly(excluded, cv2.convexHull(points), 255)
    excluded = cv2.dilate(excluded, np.ones((9, 9), np.uint8))
    skin[excluded != 0] = 0
    cv2.fillPoly(lips, [beauty.landmark_points(landmarks, beauty.LIPS, width, height)], 255)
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
        _, (x, y, w, h) = beauty.face_geometry(landmarks, width, height)
        feature_indices = (beauty.LEFT_EYE, beauty.RIGHT_EYE, beauty.NOSE,
                           beauty.MOUTH, beauty.LEFT_BROW, beauty.RIGHT_BROW)
        centers = [beauty.point_center(beauty.landmark_points(landmarks, idx, width, height))
                   for idx in feature_indices]
        cheeks = [beauty.point_center(beauty.landmark_points(landmarks, idx, width, height))
                  for idx in (beauty.LEFT_CHEEK, beauty.RIGHT_CHEEK)]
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


class GPUBeautyCamera(beauty.BeautyCamera):
    def __init__(self, root):
        self.gpu = GPURenderer()
        try:
            super().__init__(root)
        except Exception:
            if getattr(self, "cap", None) is not None:
                self.cap.release()
            if getattr(self, "face_landmarker", None) is not None:
                self.face_landmarker.close()
            self.gpu.close()
            raise

    def process_frame(self, frame):
        height, width = frame.shape[:2]
        if width > 640:
            detection_frame = cv2.resize(frame, (640, max(1, round(height * 640 / width))),
                                         interpolation=cv2.INTER_AREA)
        else:
            detection_frame = frame
        detection = self.face_landmarker.detect(detection_frame)
        if not detection.face_landmarks:
            return frame.copy()
        settings = {key: value.get() for key, value in self.settings.items()}
        return self.gpu.render(frame, detection.face_landmarks[0], settings, self.makeup_mode.get())

    def update_frame(self):
        if not self.running:
            return
        if not getattr(self, "capture_configured", False):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.capture_configured = True
            self.root.title(f"Beauty Camera GPU - {self.gpu.renderer}")
        started = time.perf_counter()
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            output = self.process_frame(frame)
            self.last_frame = output.copy()
            now = time.perf_counter()
            elapsed = now - self.previous_time
            if elapsed > 0:
                self.fps = 1.0 / elapsed
            self.previous_time = now
            if self.original_visible:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.original_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.original_label.configure(image=self.original_photo)
            if self.result_visible:
                if self.show_fps:
                    cv2.putText(output, f"FPS: {self.fps:.1f}", (15, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
                self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.video_label.configure(image=self.photo)
        else:
            self.status_label.configure(text="웹캠 프레임을 읽을 수 없습니다.")
        delay = max(1, round(1000 / 30 - (time.perf_counter() - started) * 1000))
        self.root.after(delay, self.update_frame)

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
