"""Selfie Multiclass + OpenGL GPU 뷰티 카메라.

실행 (저장소 루트 PowerShell):
  .\\CHAPTER03\\.venv\\Scripts\\python.exe "CHAPTER03\\07.실시간 웹캠 보정\\09.실시간_뷰티_카메라_SelfieMulticlass-GPU.py"

moderngl>=5.10,<6 및 OpenGL 3.3 이상이 필요합니다.
models 폴더에 face_landmarker.task와 selfie_multiclass_256x256.tflite가 필요합니다.
Windows의 MediaPipe 추론은 CPU, 피부 보정/톤/메이크업/워핑은 GPU에서 실행합니다.
720p, 최대 30 FPS를 요청하며 실제 속도는 하드웨어 및 창 표시 비용에 따라 다릅니다.
"""

import importlib.util
from pathlib import Path
import tkinter as tk

import cv2
import numpy as np


def load_camera_module(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


beauty = load_camera_module(
    "selfie_multiclass_camera", "09.실시간_뷰티_카메라_SelfieMulticlass.py"
)
gpu = load_camera_module("beauty_gpu_renderer", "08.실시간 뷰티 카메라-GPU.py")


class GPUBeautyCamera(beauty.BeautyCamera):
    capture_size = (1280, 720)
    target_fps = 30

    def __init__(self, root):
        self.gpu = gpu.GPURenderer()
        try:
            super().__init__(root)
        except Exception:
            self.gpu.close()
            raise
        self.root.title(f"Selfie Multiclass GPU - {self.gpu.renderer}")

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
