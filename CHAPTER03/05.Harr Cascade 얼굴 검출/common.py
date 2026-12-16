import cv2
import numpy as np
from pathlib import Path
import tempfile
import shutil
import uuid

# open_video()가 생성한 임시 파일을 캡처 객체와 연결해 보관합니다.
_VIDEO_TEMP_FILES = {}

def imread(path, flags=cv2.IMREAD_COLOR):
    """한글 경로를 포함한 이미지 파일을 읽습니다."""
    # 파일을 바이트 배열(uint8)로 읽은 뒤 OpenCV 이미지로 디코딩합니다.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    return image

def imwrite(path, image):
    """한글 경로를 포함한 이미지 파일로 저장합니다."""
    path = Path(path)
    # 결과 폴더가 없다면 자동으로 생성합니다.
    path.parent.mkdir(parents=True, exist_ok=True)
    # 확장자에 맞는 이미지 형식으로 인코딩합니다.
    ext = path.suffix.lower() or ".png"
    success, encoded = cv2.imencode(ext, image)
    if success:
        # NumPy tofile()로 한글 경로에도 바이트 데이터를 기록합니다.
        encoded.tofile(str(path))
    return success

def open_video(path):
    """한글 경로의 동영상을 임시 영문 경로로 복사해 엽니다."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"동영상 파일을 찾을 수 없습니다: {source}")

    # 영문 임시 폴더와 고유한 임시 파일명을 만듭니다.
    temp_dir = Path(tempfile.gettempdir()) / "opencv_unicode_video"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"video_{uuid.uuid4().hex}{source.suffix}"

    # 한글 경로의 원본 영상을 영문 경로로 복사합니다.
    shutil.copyfile(source, temp_path)
    cap = cv2.VideoCapture(str(temp_path))

    if not cap.isOpened():
        cap.release()
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"동영상을 열 수 없습니다: {source}")

    # 나중에 release_video()가 임시 파일을 삭제할 수 있도록 등록합니다.
    _VIDEO_TEMP_FILES[id(cap)] = temp_path
    return cap

def release_video(cap):
    """동영상 또는 웹캠을 해제하고 임시 동영상 파일을 정리합니다."""
    cap.release()
    temp_path = _VIDEO_TEMP_FILES.pop(id(cap), None)
    if temp_path is not None and temp_path.exists():
        temp_path.unlink()