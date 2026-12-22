import cv2
import json
from datetime import datetime

# 한글 경로도 읽을 수 있는 공통 이미지 함수를 사용합니다.
from common import imread

image = imread("./outputs/생성된_QR코드.png")
if image is None:
    raise FileNotFoundError("./outputs/생성된_QR코드.png를 찾을 수 없습니다.")

# QR 코드 검출기를 생성합니다.
detector = cv2.QRCodeDetector()
# QR 코드에서 데이터를 검출하고 해독합니다.
data, points, _ = detector.detectAndDecode(image)

result = {
    "detected": points is not None,
    "data": data if data else None,
    "read_at": datetime.now().isoformat(timespec="seconds")
}

with open("./outputs/qr_result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=4)

print(result)
