import cv2
import numpy as np
from barcode import EAN13
from barcode.writer import ImageWriter
from common import imwrite

# EAN-13 바코드에 사용할 12자리 숫자 데이터입니다.
# 실제 상품에 부여된 정식 상품 식별 번호를 임의로 대체하지 않도록
# 수업용 예제 번호로만 사용합니다.
product_number = "880123456789"

# EAN13 객체를 생성합니다.
# ImageWriter()를 지정하면 바코드를 PNG 등 이미지 파일로 렌더링할 수 있습니다.
barcode = EAN13(product_number, writer=ImageWriter())

# 바코드 이미지를 Pillow 이미지 객체로 생성합니다.
# 마지막 체크 숫자는 python-barcode가 자동으로 계산합니다.
barcode_image = barcode.render()

# Pillow 이미지(RGB)를 NumPy 배열로 변환합니다.
barcode_rgb = np.array(barcode_image.convert("RGB"))

# OpenCV의 기본 색상 순서인 BGR로 변환합니다.
barcode_bgr = cv2.cvtColor(barcode_rgb, cv2.COLOR_RGB2BGR)

# 공통 imwrite() 함수를 이용해 한글 경로로 저장합니다.
# imwrite()가 저장할 폴더가 없다면 자동으로 생성합니다.
success = imwrite("outputs/생성된_EAN13_바코드.png", barcode_bgr)

if success:
    print("EAN-13 바코드 생성 및 저장 완료")
    print("입력한 12자리:", product_number)
    print("저장 경로: outputs/생성된_EAN13_바코드.png")
else:
    raise RuntimeError("바코드 이미지 저장에 실패했습니다.")

# 생성된 바코드 이미지를 화면에 표시합니다.
cv2.imshow("Generated EAN-13 Barcode", barcode_bgr)
cv2.waitKey(0)
cv2.destroyAllWindows()