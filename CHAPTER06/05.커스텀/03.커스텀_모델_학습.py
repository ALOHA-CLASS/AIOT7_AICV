import shutil
from pathlib import Path

import yaml


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset"
CONFIG_PATH = DATASET_DIR / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAME = "yolo26n.pt"
OUTPUT_MODEL_PATH = BASE_DIR / "yolo-custom.pt"
EPOCHS = 50
IMAGE_SIZE = 640


def check_dataset():
    if not CONFIG_PATH.is_file():
        raise ValueError(f"데이터셋 설정이 없습니다: {CONFIG_PATH}\n01.이미지_수집.py를 먼저 실행하세요.")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"데이터셋 설정이 올바르지 않습니다: {CONFIG_PATH}")

    names = config.get("names")
    if isinstance(names, dict):
        try:
            class_names = {int(key): value for key, value in names.items()}
        except (TypeError, ValueError) as error:
            raise ValueError("클래스 ID는 0부터 시작하는 정수여야 합니다.") from error
        if len(class_names) != len(names):
            raise ValueError("중복된 클래스 ID가 있습니다.")
    elif isinstance(names, list):
        class_names = dict(enumerate(names))
    else:
        class_names = {}
    class_ids = set(class_names)
    if not class_ids or class_ids != set(range(len(class_ids))):
        raise ValueError("data.yaml에 0부터 연속된 클래스 ID를 등록해야 합니다.")

    for split in ("train", "val"):
        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split
        if not image_dir.is_dir():
            raise ValueError(f"{split} 이미지 폴더가 없습니다: {image_dir}")
        images = sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"{split} 이미지가 없습니다. 라벨링된 이미지를 추가하세요: {image_dir}")

        box_count = 0
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise ValueError(f"라벨 파일이 없습니다: {label}")
            for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                values = line.split()
                try:
                    if len(values) != 5:
                        raise ValueError("항목은 5개여야 합니다.")
                    class_id = int(values[0])
                    x, y, width, height = (float(value) for value in values[1:])
                    if class_id not in class_ids:
                        raise ValueError("등록되지 않은 클래스 ID입니다.")
                    if not all(0 <= value <= 1 for value in (x, y, width, height)) or width <= 0 or height <= 0:
                        raise ValueError("좌표와 박스 크기는 0~1 범위여야 합니다.")
                except ValueError as error:
                    raise ValueError(f"잘못된 라벨 {label}:{line_number}: {error}") from error
                box_count += 1
        if not box_count:
            raise ValueError(f"{split}에 라벨링된 객체가 없습니다.")
        print(f"{split}: 이미지 {len(images)}개, 객체 {box_count}개")

    if Path(config.get("path", "")).resolve() != DATASET_DIR.resolve():
        raise ValueError("data.yaml의 path가 현재 데이터셋 폴더와 다릅니다. 01.이미지_수집.py를 다시 실행하세요.")
    return class_names


def select_training_model(yolo, class_names):
    if OUTPUT_MODEL_PATH.is_file():
        custom = yolo(str(OUTPUT_MODEL_PATH))
        architecture = Path(str(custom.model.yaml.get("yaml_file", ""))).stem.lower()
        if architecture.startswith("yolo26"):
            for class_id, name in custom.names.items():
                if class_names.get(class_id) != name:
                    raise ValueError(
                        f"기존 모델의 클래스 {class_id}: {name}과 data.yaml이 다릅니다. "
                        "기존 클래스의 ID와 이름을 유지하세요."
                    )
            if len(class_names) > len(custom.names):
                print("새 클래스가 추가되어 일부 탐지 헤드가 다시 초기화될 수 있습니다.")
            print("기존 YOLO26 커스텀 가중치로 전체 데이터셋을 추가 학습합니다. 옵티마이저는 새로 시작합니다.")
            return custom
        print("기존 커스텀 모델이 YOLO26이 아니므로 YOLO26 기본 가중치부터 시작합니다.")
    return yolo(str(BASE_DIR / MODEL_NAME))


def main():
    try:
        class_names = check_dataset()
    except ValueError as error:
        raise SystemExit(str(error)) from error

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Ultralytics가 필요합니다. pip install ultralytics 명령으로 설치하세요.") from error

    try:
        model = select_training_model(YOLO, class_names)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print("\n전체 데이터셋으로 학습을 시작합니다.")
    model.train(
        data=str(CONFIG_PATH),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        project=str(BASE_DIR / "runs" / "detect"),
        name="train_custom",
    )
    best_model_path = Path(model.trainer.best)
    if not best_model_path.is_file():
        raise SystemExit(f"학습된 최적 모델을 찾을 수 없습니다: {best_model_path}")
    shutil.copy2(best_model_path, OUTPUT_MODEL_PATH)
    print(f"\n커스텀 모델 저장 완료: {OUTPUT_MODEL_PATH}")


if __name__ == "__main__":
    main()
