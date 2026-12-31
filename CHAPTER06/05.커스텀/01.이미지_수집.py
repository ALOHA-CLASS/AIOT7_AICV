import re
import time
import uuid
from io import BytesIO
from pathlib import Path
from urllib.parse import quote_plus

import requests
import yaml
from PIL import Image, UnidentifiedImageError
from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset"
CONFIG_PATH = DATASET_DIR / "data.yaml"
WAIT_SECONDS = 15
GOOGLE_URL = "https://www.google.com/search?tbm=isch&q={}"
NAVER_URL = "https://search.naver.com/search.naver?where=image&query={}"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ORDER = ("train", "val", "test", "train", "train", "train", "train", "train", "train", "train")


def prepare_dataset():
    for split in ("train", "val", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    if not CONFIG_PATH.exists():
        config = {
            "path": str(DATASET_DIR.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {},
        }
        with CONFIG_PATH.open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    else:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError(f"데이터셋 설정이 올바르지 않습니다: {CONFIG_PATH}")
        if config.get("path") != str(DATASET_DIR.resolve()):
            config["path"] = str(DATASET_DIR.resolve())
            with CONFIG_PATH.open("w", encoding="utf-8") as file:
                yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)

    print("데이터셋 폴더:", DATASET_DIR.resolve())


def register_class(class_name, class_id=None):
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    raw_names = config.get("names", {})
    if isinstance(raw_names, list):
        names = dict(enumerate(raw_names))
    elif isinstance(raw_names, dict):
        names = {int(key): value for key, value in raw_names.items()}
    else:
        raise ValueError("클래스 목록이 올바르지 않습니다.")
    if set(names) != set(range(len(names))):
        raise ValueError("클래스 ID는 0부터 연속되어야 합니다.")
    if class_id is not None:
        if class_id in names:
            if class_name and names[class_id] != class_name:
                raise ValueError(f"ID {class_id}는 이미 '{names[class_id]}' 클래스에 사용 중입니다.")
            return class_id
        if class_id != len(names):
            raise ValueError(f"새 클래스 ID는 {len(names)}이어야 합니다.")
        if not class_name:
            raise ValueError("새 클래스의 이름을 입력하세요.")
        if class_name in names.values():
            raise ValueError("이미 등록된 클래스 이름입니다. 기존 ID를 사용하세요.")
        names[class_id] = class_name
        config["names"] = dict(sorted(names.items()))
        with CONFIG_PATH.open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
        return class_id

    for class_id, name in names.items():
        if name == class_name:
            return class_id

    new_id = max(names.keys(), default=-1) + 1
    names[new_id] = class_name
    config["names"] = dict(sorted(names.items()))

    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    return new_id


def validate_dataset():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    class_ids = {int(key) for key in config.get("names", {})}

    for split in ("train", "val", "test"):
        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split
        images = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        missing = []
        invalid = []

        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                missing.append(image_path.name)
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                try:
                    if len(values) != 5:
                        raise ValueError("항목 개수 오류")
                    class_id = int(values[0])
                    coords = [float(value) for value in values[1:]]
                    if class_id not in class_ids:
                        raise ValueError("클래스 ID 오류")
                    if not all(0 <= value <= 1 for value in coords):
                        raise ValueError("좌표 범위 오류")
                    if coords[2] <= 0 or coords[3] <= 0:
                        raise ValueError("박스 크기 오류")
                except ValueError:
                    invalid.append(label_path.name)
                    break

        print(f"{split}: 이미지 {len(images)}개 / 라벨 누락 {len(missing)}개 / 라벨 오류 {len(invalid)}개")
        if missing:
            print("누락 예시:", missing[:5])
        if invalid:
            print("오류 예시:", invalid[:5])


def create_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--lang=ko-KR")
    return webdriver.Chrome(options=options)


def collect_image_urls(driver, search_url, target_count):
    driver.get(search_url)
    WebDriverWait(driver, WAIT_SECONDS).until(
        EC.presence_of_element_located((By.TAG_NAME, "img"))
    )
    image_urls = set()
    previous_count = 0
    no_change_count = 0
    print("[이미지 검색] 검색 페이지 로딩 완료")

    for page in range(30):
        for image in driver.find_elements(By.TAG_NAME, "img"):
            try:
                src = image.get_attribute("data-src") or image.get_attribute("src") or ""
                srcset = image.get_attribute("srcset")
                if srcset:
                    candidates = [
                        item.strip().split()[0]
                        for item in srcset.split(",")
                        if item.strip()
                    ]
                    if candidates:
                        src = candidates[-1]
                if src.startswith(("http://", "https://")):
                    image_urls.add(src)
            except WebDriverException as error:
                print(f"[이미지 URL 읽기 실패] {error}")

        print(f"[스크롤 {page + 1}] 수집된 이미지 URL: {len(image_urls)}개")
        if len(image_urls) >= target_count:
            break
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.5)
        if len(image_urls) == previous_count:
            no_change_count += 1
        else:
            no_change_count = 0
        previous_count = len(image_urls)
        if no_change_count >= 4:
            break

    return list(image_urls)


def download_image(url, session):
    try:
        response = session.get(url, timeout=10)
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as image:
            return image.convert("RGB")
    except (requests.RequestException, UnidentifiedImageError, OSError, ValueError) as error:
        print(f"[다운로드 실패] {url}: {error}")
        return None


def save_images(image_urls, class_id, target_count, session, min_size):
    success_count = 0
    counts = {
        split: sum(
            1 for path in (DATASET_DIR / "images" / split).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for split in ("train", "val", "test")
    }
    for url in image_urls:
        if success_count >= target_count:
            break
        print(f"[다운로드] {success_count + 1}/{target_count}")
        image = download_image(url, session)
        if image is None:
            continue
        if min(image.size) <= min_size:
            print(f"[작은 이미지 제외] {image.width}x{image.height}px: {url}")
            continue
        split = SPLIT_ORDER[sum(counts.values()) % len(SPLIT_ORDER)]
        stem = f"class_{class_id}_{uuid.uuid4().hex}"
        image_path = DATASET_DIR / "images" / split / f"{stem}.jpg"
        image_created = False
        try:
            with image_path.open("xb") as file:
                image_created = True
                image.save(file, format="JPEG", quality=90)
        except OSError:
            if image_created:
                image_path.unlink()
            raise
        counts[split] += 1
        success_count += 1
        print(f"[저장 완료] {split}: {image_path.name}")
        time.sleep(0.3)
    return success_count


def main():
    print("=" * 45)
    print("       이미지 수집 및 데이터셋 관리")
    print("=" * 45)
    prepare_dataset()

    print("\n[1] 검색엔진 선택")
    print("1. Google 이미지 검색")
    print("2. Naver 이미지 검색")
    print("3. Google + Naver")
    engines = {"1": ["google"], "2": ["naver"], "3": ["google", "naver"]}
    engine = input("선택하세요: ").strip()
    if engine not in engines:
        print("잘못된 선택입니다.")
        return

    keyword = input("\n검색 키워드: ").strip()
    if not keyword:
        print("검색 키워드를 입력하세요.")
        return
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', keyword) or keyword in (".", "..") or keyword.endswith("."):
        print("키워드에 파일명으로 사용할 수 없는 문자가 있습니다.")
        return

    try:
        target_count = int(input("수집할 이미지 개수: ").strip())
        if target_count <= 0:
            print("이미지 개수는 1개 이상이어야 합니다.")
            return
    except ValueError:
        print("숫자를 입력하세요.")
        return

    try:
        min_size_text = input("제외할 최소 이미지 크기(px, 기본 32, 0: 제외 안 함): ").strip()
        min_size = int(min_size_text) if min_size_text else 32
        if min_size < 0:
            raise ValueError
    except ValueError:
        print("이미지 크기는 0 이상의 정수로 입력하세요.")
        return
    print(f"가로 또는 세로가 {min_size}px 이하인 이미지는 제외합니다.")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    existing_names = config.get("names", {})
    existing_names = dict(enumerate(existing_names)) if isinstance(existing_names, list) else existing_names
    print("\n등록된 클래스:", ", ".join(f"{key}: {value}" for key, value in existing_names.items()) or "없음")
    class_id_text = input("클래스 ID (Enter: 이름으로 자동 등록/선택): ").strip()
    try:
        if class_id_text:
            class_id = int(class_id_text)
            existing_name = existing_names.get(class_id, existing_names.get(str(class_id)))
            class_name = existing_name or input("새 클래스 이름 (Enter: 검색 키워드): ").strip() or keyword
            class_id = register_class(class_name, class_id)
        else:
            class_name = input("등록할 클래스 이름 (Enter: 검색 키워드): ").strip() or keyword
            class_id = register_class(class_name)
    except ValueError as error:
        print(f"클래스 설정 오류: {error}")
        return
    print(f"등록된 클래스: {class_name} (ID: {class_id})")

    driver = create_driver()
    try:
        with requests.Session() as session:
            session.headers.update({
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
                )
            })
            all_image_urls = []
            encoded_keyword = quote_plus(keyword)
            for selected_engine in engines[engine]:
                print(f"\n[{selected_engine} 이미지 검색]")
                url_template = GOOGLE_URL if selected_engine == "google" else NAVER_URL
                image_urls = collect_image_urls(driver, url_template.format(encoded_keyword), target_count)
                print(f"[검색 완료] {selected_engine}: {len(image_urls)}개")
                all_image_urls.extend(image_urls)

            all_image_urls = list(dict.fromkeys(all_image_urls))
            print(f"\n전체 이미지 URL: {len(all_image_urls)}개")
            print("[이미지 다운로드 시작]")
            success_count = save_images(all_image_urls, class_id, target_count, session, min_size)
    finally:
        driver.quit()

    print(f"\n이미지 수집 완료: {success_count}/{target_count}개")
    if success_count < target_count:
        print("이미지 URL 부족, 다운로드 실패 또는 크기 제한으로 요청 수량보다 적게 저장되었습니다.")
    print(f"저장 위치: {DATASET_DIR}")
    print("이미지만 수집했습니다. 객체 탐지 학습에는 별도의 라벨링이 필요합니다.")


if __name__ == "__main__":
    main()
