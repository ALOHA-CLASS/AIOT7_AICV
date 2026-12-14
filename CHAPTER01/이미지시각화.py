import cv2
import matplotlib.pyplot as plt

image = cv2.imread("images/sample.jpg")

if image is None:
    raise FileNotFoundError("images/sample.jpg 파일을 찾을 수 없어요.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 5))
plt.imshow(rgb)
plt.title("OpenCV Image")
plt.axis("off")
plt.show()