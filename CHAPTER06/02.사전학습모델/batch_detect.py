from pathlib import Path  # 폴더와 파일 경로를 처리한다.
from collections import Counter  # 클래스별 객체 수를 집계한다.
import csv  # 분석 결과를 CSV로 저장한다.

import cv2  # 이미지 읽기와 저장을 처리한다.
import torch  # CUDA 사용 가능 여부를 확인한다.
import matplotlib.pyplot as plt  # 통계 그래프를 생성한다.
from ultralytics import YOLO  # 사전학습 YOLO 모델을 불러온다.


# ==========================================
# 1. 프로젝트 경로 및 분석 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent  # 현재 Python 파일이 있는 폴더를 기준으로 한다.
INPUT_DIR = BASE_DIR / "input"  # 원본 이미지 폴더를 지정한다.
OUTPUT_DIR = BASE_DIR / "output"  # 분석 결과 폴더를 지정한다.
RESULT_IMAGE_DIR = OUTPUT_DIR / "images"  # 탐지 결과 이미지 폴더를 지정한다.

MODEL_NAME = "yolo11n.pt"  # 사용할 사전학습 모델을 지정한다.
CONFIDENCE = 0.25  # Confidence 임계값을 지정한다.
IMAGE_SIZE = 640  # 모델 입력 이미지 크기를 지정한다.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # 지원할 확장자를 지정한다.

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # 결과 폴더를 생성한다.
RESULT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)  # 결과 이미지 폴더를 생성한다.


# ==========================================
# 2. 실행 장치 및 모델 준비
# ==========================================

DEVICE = 0 if torch.cuda.is_available() else "cpu"  # CUDA가 가능하면 첫 번째 GPU를 사용한다.

print("=" * 60)  # 구분선을 출력한다.
print("YOLO 이미지 일괄 분석 프로그램")  # 프로그램 제목을 출력한다.
print("실행 장치:", DEVICE)  # 연산 장치를 출력한다.

if torch.cuda.is_available():  # GPU 사용 가능 여부를 확인한다.
    print("GPU:", torch.cuda.get_device_name(0))  # GPU 이름을 출력한다.
else:  # GPU를 사용할 수 없는 경우이다.
    print("CPU 모드로 실행합니다.")  # CPU 사용 안내를 출력한다.

model = YOLO(MODEL_NAME)  # 사전학습 YOLO 모델을 불러온다.


# ==========================================
# 3. 입력 폴더 이미지 수집
# ==========================================

image_files = sorted(  # 파일명을 기준으로 정렬한다.
    path for path in INPUT_DIR.iterdir()  # 입력 폴더의 파일을 확인한다.
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS  # 이미지 파일만 선택한다.
)

if not image_files:  # 분석할 이미지가 없는지 확인한다.
    print(f"분석할 이미지가 없습니다: {INPUT_DIR}")  # 이미지 추가 안내를 출력한다.
    raise SystemExit(0)  # 프로그램을 정상 종료한다.

print("분석 대상 이미지:", len(image_files), "장")  # 이미지 수를 출력한다.


# ==========================================
# 4. 통계 저장용 데이터 준비
# ==========================================

image_summary = []  # 이미지별 통계를 저장한다.
detection_details = []  # 객체별 상세 정보를 저장한다.
total_class_counts = Counter()  # 전체 클래스별 개수를 누적한다.


# ==========================================
# 5. 이미지별 객체 탐지
# ==========================================

for index, image_path in enumerate(image_files, start=1):  # 모든 이미지를 순서대로 분석한다.
    print(f"\n[{index}/{len(image_files)}] 분석 중: {image_path.name}")  # 현재 파일을 출력한다.

    try:  # 이미지 처리 오류를 개별적으로 처리한다.
        image = cv2.imread(str(image_path))  # OpenCV로 이미지를 읽는다.

        if image is None:  # 이미지 읽기에 실패했는지 확인한다.
            print("이미지를 읽을 수 없어 건너뜁니다.")  # 오류 안내를 출력한다.
            continue  # 다음 이미지로 이동한다.

        result = model.predict(  # 현재 이미지의 객체를 탐지한다.
            source=image,  # 입력 이미지를 전달한다.
            conf=CONFIDENCE,  # Confidence 임계값을 적용한다.
            imgsz=IMAGE_SIZE,  # 입력 이미지 크기를 지정한다.
            device=DEVICE,  # GPU 또는 CPU를 지정한다.
            verbose=False  # 상세 로그를 줄인다.
        )[0]  # 첫 번째 결과를 가져온다.

        image_counts = Counter()  # 현재 이미지의 클래스별 개수를 집계한다.

        for box in result.boxes:  # 탐지된 객체를 반복한다.
            class_id = int(box.cls.item())  # 클래스 ID를 정수로 변환한다.
            class_name = model.names[class_id]  # 클래스 ID를 이름으로 변환한다.
            confidence = float(box.conf.item())  # Confidence 점수를 추출한다.
            x1, y1, x2, y2 = box.xyxy[0].tolist()  # Bounding Box 좌표를 가져온다.

            image_counts[class_name] += 1  # 현재 이미지의 클래스 개수를 증가시킨다.
            total_class_counts[class_name] += 1  # 전체 클래스 개수를 증가시킨다.

            detection_details.append({  # 객체별 상세 정보를 저장한다.
                "image": image_path.name,  # 원본 파일명을 기록한다.
                "class_name": class_name,  # 클래스명을 기록한다.
                "confidence": round(confidence, 4),  # Confidence 점수를 기록한다.
                "x1": round(x1, 2),  # 왼쪽 좌표를 기록한다.
                "y1": round(y1, 2),  # 위쪽 좌표를 기록한다.
                "x2": round(x2, 2),  # 오른쪽 좌표를 기록한다.
                "y2": round(y2, 2)  # 아래쪽 좌표를 기록한다.
            })

        total_objects = len(result.boxes)  # 현재 이미지의 전체 탐지 수를 계산한다.

        image_summary.append({  # 이미지별 통계를 저장한다.
            "image": image_path.name,  # 파일명을 기록한다.
            "total_objects": total_objects,  # 전체 탐지 수를 기록한다.
            "class_counts": dict(image_counts)  # 클래스별 개수를 기록한다.
        })

        annotated_image = result.plot()  # Bounding Box, 클래스명, Confidence가 표시된 이미지를 생성한다.
        output_image_path = RESULT_IMAGE_DIR / f"{image_path.stem}_detected.jpg"  # 결과 경로를 만든다.
        cv2.imwrite(str(output_image_path), annotated_image)  # 탐지 결과 이미지를 파일로 저장한다.

        # cv2.imshow(f"YOLO Detection: {image_path.name}", annotated_image)  # 현재 이미지의 탐지 결과를 화면에 표시한다.
        print("탐지 객체 수:", total_objects)  # 탐지 수를 출력한다.
        print("클래스별 개수:", dict(image_counts))  # 클래스별 개수를 출력한다.
        print("결과 이미지:", output_image_path.resolve())  # 저장된 이미지 경로를 출력한다.
        print("이미지 창에서 아무 키나 누르면 다음 이미지로 넘어갑니다.")  # 조작 방법을 안내한다.

        # cv2.waitKey(0)  # 키 입력을 기다린다.
        # cv2.destroyAllWindows()  # 현재 이미지 창을 닫고 다음 이미지로 이동한다.

    except Exception as error:  # 현재 이미지 처리 중 오류가 발생한 경우이다.
        print("이미지 처리 오류:", error)  # 오류 내용을 출력한다.
        continue  # 다음 이미지로 이동한다.


# ==========================================
# 6. 이미지별 통계 CSV 저장
# ==========================================

image_csv_path = OUTPUT_DIR / "image_summary.csv"  # 이미지별 CSV 경로를 지정한다.

with image_csv_path.open("w", newline="", encoding="utf-8-sig") as file:  # CSV 파일을 연다.
    fields = ["image", "total_objects", "class_counts"]  # CSV 열 이름을 지정한다.
    writer = csv.DictWriter(file, fieldnames=fields)  # CSV 작성기를 생성한다.
    writer.writeheader()  # 헤더를 기록한다.

    for row in image_summary:  # 이미지별 통계를 반복한다.
        writer.writerow({  # 한 행을 기록한다.
            "image": row["image"],  # 파일명을 기록한다.
            "total_objects": row["total_objects"],  # 탐지 수를 기록한다.
            "class_counts": str(row["class_counts"])  # 클래스별 개수를 기록한다.
        })


# ==========================================
# 7. 객체별 상세 정보 CSV 저장
# ==========================================

detail_csv_path = OUTPUT_DIR / "detection_details.csv"  # 상세 CSV 경로를 지정한다.
detail_fields = ["image", "class_name", "confidence", "x1", "y1", "x2", "y2"]  # CSV 열을 지정한다.

with detail_csv_path.open("w", newline="", encoding="utf-8-sig") as file:  # 상세 CSV 파일을 연다.
    writer = csv.DictWriter(file, fieldnames=detail_fields)  # CSV 작성기를 생성한다.
    writer.writeheader()  # 헤더를 기록한다.
    writer.writerows(detection_details)  # 모든 객체 정보를 기록한다.


# ==========================================
# 8. 클래스별 통계 CSV 저장
# ==========================================

class_csv_path = OUTPUT_DIR / "class_summary.csv"  # 클래스별 CSV 경로를 지정한다.

with class_csv_path.open("w", newline="", encoding="utf-8-sig") as file:  # 클래스별 CSV 파일을 연다.
    writer = csv.writer(file)  # CSV 작성기를 생성한다.
    writer.writerow(["class_name", "count"])  # 헤더를 기록한다.

    for class_name, count in total_class_counts.most_common():  # 탐지 수가 많은 순서로 반복한다.
        writer.writerow([class_name, count])  # 클래스명과 개수를 기록한다.


# ==========================================
# 9. 클래스별 탐지 통계 그래프
# ==========================================

if total_class_counts:  # 탐지된 객체가 있는지 확인한다.
    class_names = [name for name, count in total_class_counts.most_common()]  # 클래스명을 정렬한다.
    class_values = [count for name, count in total_class_counts.most_common()]  # 클래스별 개수를 준비한다.

    plt.figure(figsize=(10, 6))  # 그래프 크기를 지정한다.
    plt.bar(class_names, class_values)  # 클래스별 막대그래프를 그린다.
    plt.title("Total Object Detection by Class")  # 그래프 제목을 지정한다.
    plt.xlabel("Class")  # X축 이름을 지정한다.
    plt.ylabel("Detection Count")  # Y축 이름을 지정한다.
    plt.xticks(rotation=45, ha="right")  # 클래스명이 겹치지 않게 회전한다.
    plt.tight_layout()  # 그래프 여백을 조정한다.
    plt.savefig(OUTPUT_DIR / "class_summary.png", dpi=150)  # 그래프를 저장한다.
    plt.close()  # 그래프 리소스를 정리한다.


# ==========================================
# 10. 이미지별 탐지 수 그래프
# ==========================================

if image_summary:  # 정상 분석된 이미지가 있는지 확인한다.
    image_names = [row["image"] for row in image_summary]  # 이미지 파일명을 준비한다.
    object_counts = [row["total_objects"] for row in image_summary]  # 이미지별 탐지 수를 준비한다.

    plt.figure(figsize=(12, 6))  # 그래프 크기를 지정한다.
    plt.bar(image_names, object_counts)  # 이미지별 막대그래프를 그린다.
    plt.title("Object Detection Count by Image")  # 그래프 제목을 지정한다.
    plt.xlabel("Image")  # X축 이름을 지정한다.
    plt.ylabel("Detection Count")  # Y축 이름을 지정한다.
    plt.xticks(rotation=45, ha="right")  # 파일명이 겹치지 않게 회전한다.
    plt.tight_layout()  # 그래프 여백을 조정한다.
    plt.savefig(OUTPUT_DIR / "image_summary.png", dpi=150)  # 그래프를 저장한다.
    plt.close()  # 그래프 리소스를 정리한다.


# ==========================================
# 11. 최종 분석 결과 출력
# ==========================================

print("\n" + "=" * 60)  # 최종 구분선을 출력한다.
print("전체 분석 완료")  # 완료 메시지를 출력한다.
print("정상 분석 이미지:", len(image_summary), "장")  # 처리된 이미지 수를 출력한다.
print("전체 탐지 객체:", sum(total_class_counts.values()), "개")  # 전체 객체 수를 출력한다.
print("클래스별 통계:", dict(total_class_counts))  # 클래스별 통계를 출력한다.
print("결과 저장 위치:", OUTPUT_DIR)  # 결과 폴더를 출력한다.
print("=" * 60)  # 구분선을 출력한다.