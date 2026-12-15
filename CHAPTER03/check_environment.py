import sys
import cv2
import mediapipe as mp
import numpy as np
import PIL
import qrcode
import barcode

print("Python:", sys.version)
print("Python 실행 경로:", sys.executable)
print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)
print("Pillow:", PIL.__version__)
print("qrcode:", getattr(qrcode, "__version__", "설치 확인 완료"))
print("python-barcode:", getattr(barcode, "__version__", "설치 확인 완료"))

try:
    from pyzbar.pyzbar import decode
    print("pyzbar: 설치 및 모듈 로드 성공")
except Exception as error:
    print("pyzbar 로드 실패:", error)

print("개발환경 기본 확인 완료")