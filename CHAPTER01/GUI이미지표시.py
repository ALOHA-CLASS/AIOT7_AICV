import cv2

image = cv2.imread("images/sample.jpg")

if image is None:
    raise FileNotFoundError("images/sample.jpg 파일을 찾을 수 없어요.")

cv2.imshow("OpenCV Image", image) # 이미지 창을 띄워서 표시
cv2.waitKey(0)                    # 키 입력을 기다림 
cv2.destroyAllWindows()           # 모든 OpenCV 창을 닫음