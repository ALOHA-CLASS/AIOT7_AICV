import cv2

image = cv2.imread("images/sample.jpg")

if image is None:
    raise FileNotFoundError(
        "이미지를 읽지 못했어요. 경로와 파일명을 확인해 주세요."
    )

print("이미지 shape:", image.shape)
print("이미지 dtype:", image.dtype)

# 복사본을 파일로 저장
cv2.imwrite("images/sample_copy.jpg", image)
print("이미지 저장 완료")