import cv2
import numpy as np
import qrcode
from qrcode.constants import ERROR_CORRECT_M
from common import imwrite

# QR 코드에 저장할 데이터입니다.
# URL뿐 아니라 한글 문장, 숫자, 연락처 등의 문자열도 저장할 수 있습니다.
qr_data = "https://google.com"

# QRCode 객체를 생성합니다.
qr = qrcode.QRCode(
    version=None,                 # 데이터 양에 맞춰 QR 버전을 자동으로 선택합니다.
    error_correction=ERROR_CORRECT_M,  # 중간 수준의 오류 정정을 적용합니다.
    box_size=10,                  # 모듈 한 칸을 10픽셀 크기로 출력합니다.
    border=10                      # QR 코드 바깥쪽에 여백(Quiet Zone)을 둡니다.
)

# QR 코드에 저장할 데이터를 추가합니다.
qr.add_data(qr_data)

# 데이터 양에 맞는 QR 코드 크기를 계산합니다.
qr.make(fit=True)

# 검은색 모듈과 흰색 배경으로 QR 코드 이미지를 만듭니다.
qr_image = qr.make_image(
    fill_color="black",
    back_color="white"
)

# Pillow 이미지를 RGB 형식의 NumPy 배열로 변환합니다.
qr_rgb = np.array(qr_image.convert("RGB"))

# OpenCV에서 사용하는 BGR 색상 순서로 변환합니다.
qr_bgr = cv2.cvtColor(qr_rgb, cv2.COLOR_RGB2BGR)

# 공통 imwrite() 함수를 이용해 한글 파일명으로 저장합니다.
success = imwrite("outputs/생성된_QR코드.png", qr_bgr)

if success:
    print("QR 코드 생성 및 저장 완료")
    print("저장 데이터:", qr_data)
    print("저장 경로: outputs/생성된_QR코드.png")
else:
    raise RuntimeError("QR 코드 이미지 저장에 실패했습니다.")

# 생성된 QR 코드 이미지를 화면에 표시합니다.
cv2.imshow("Generated QR Code", qr_bgr)
cv2.waitKey(0)
cv2.destroyAllWindows()