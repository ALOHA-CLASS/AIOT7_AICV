* [ ]

# MediaPipe Tasks 개발환경 가이드

## 어떤 환경인가요?

`mp.solutions` 대신 MediaPipe **Tasks API**를 사용하는 환경입니다. 새 프로젝트에
적합하며, 이 문서는 Windows 64비트와 Python 3.12를 기준으로 합니다.

> **주의:** 현재 [`test6.py`](./test6.py)는 `mp.solutions.face_mesh.FaceMesh`를
> 사용하므로 이 환경에서 그대로 실행할 수 없습니다. 기존 코드를 그대로 실행하려면
> [Solutions 호환 환경](./MediaPipe_Solutions_호환_개발환경.md)을 사용하세요.

## 1. Python과 가상환경 준비

프로젝트 루트에서 PowerShell을 열고 Python 3.12가 있는지 확인합니다.

```powershell
py -3.12 --version
```

명령이 실패하면 Python 3.12 64비트를 설치하세요. 기존 환경을 덮어쓰지 않도록
Tasks 전용 가상환경을 만듭니다.

```powershell
py -3.12 -m venv test\tasks\.venv
```

이하 명령은 가상환경을 활성화하지 않고 해당 Python을 직접 실행합니다. VS Code에서는
**Python: Select Interpreter**에서 `test\tasks\.venv\Scripts\python.exe`를 선택하세요.

## 2. 패키지 설치

아래는 이 작업 환경에서 확인한 버전 조합입니다. `opencv-python`과
`opencv-contrib-python`은 같은 `cv2` 모듈을 제공하므로 함께 설치하지 않습니다.

```powershell
.\test\tasks\.venv\Scripts\python.exe -m pip install "mediapipe==1.4.0" "opencv-python==5.1.0.95" "numpy==2.5.5" "Pillow==13.0.0"
.\test\tasks\.venv\Scripts\python.exe -m pip check
```

`No broken requirements found.`가 출력되는지 확인합니다. 버전을 바꾼다면 패키지,
Python, 운영체제의 호환성을 다시 확인하세요.

## 3. API 확인

```powershell
@'
import sys
import mediapipe as mp
import cv2
import numpy as np
from PIL import Image

print("Python:", sys.executable)
print("MediaPipe:", mp.__version__)
print("solutions:", hasattr(mp, "solutions"))
print("Tasks FaceLandmarker:", mp.tasks.vision.FaceLandmarker)
print("OpenCV / NumPy / Pillow:", cv2.__version__, np.__version__, Image.__version__)
'@ | .\test\tasks\.venv\Scripts\python.exe -
```

* [ ] 위 버전에서는 `solutions: False`가 정상입니다. `python.exe` 경로가 예상과 다르다면
  명령이나 VS Code에서 선택한 인터프리터를 확인하세요.

## 4. Face Landmarker 모델과 추론 확인

Tasks의 Face Landmarker는 별도의 모델 파일이 필요합니다. 다음 명령은 Google
Cloud Storage의 공개 모델을 `test\models`에 다운로드합니다. 모델 파일은 별도
데이터이므로 저장소에 실수로 커밋하지 않도록 주의하세요.

```powershell
New-Item -ItemType Directory -Force test\models | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile test\models\face_landmarker.task
```

프로젝트 루트에서 다음을 실행합니다. 검은 이미지를 사용하므로 카메라와 얼굴 사진은
필요하지 않습니다.

```powershell
@'
import mediapipe as mp
import numpy as np
from pathlib import Path

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_buffer=Path(r"test\models\face_landmarker.task").read_bytes()
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1,
)

with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)
    print("Detected faces:", len(result.face_landmarks))
'@ | .\test\tasks\.venv\Scripts\python.exe -
```

오류 없이 `Detected faces: 0`이 나오면 모델 생성과 추론이 동작한 것입니다.
카메라 동작 자체를 검증한 것은 아닙니다.

## 5. 기존 코드와의 호환성

| 기존 Solutions 코드                            | Tasks에서의 방식                                                                           |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `mp.solutions.face_mesh.FaceMesh(...)`       | 모델 경로와 옵션으로 `mp.tasks.vision.FaceLandmarker.create_from_options(...)` 생성      |
| `face_mesh.process(rgb)`                     | `mp.Image`로 변환 후 모드에 맞게 `detect`, `detect_for_video`, `detect_async` 호출 |
| `result.multi_face_landmarks[0].landmark[i]` | `result.face_landmarks[0][i]`                                                            |

단순히 생성자 이름만 바꾸면 기존 프로그램이 동작하지 않습니다. 입력 타입, 결과 구조,
설정과 수명 주기를 함께 바꿔야 합니다. `test6.py`의 `landmark_points`도 현재
`.landmark[index]`를 사용하므로 변경이 필요합니다. 웹캠에는 영상용 `VIDEO` 또는
비동기 `LIVE_STREAM` 모드를 사용하며, 증가하는 밀리초 타임스탬프가 필요합니다.
OpenCV 프레임은 BGR이므로 MediaPipe에 전달하기 전에 RGB로 변환하세요.

## 6. 오류와 성능

- `module 'mediapipe' has no attribute 'solutions'`: Tasks 환경에서 이전 코드를
  실행한 것입니다. 코드를 Tasks로 이관하거나 Solutions 호환 환경을 사용하세요.
- 모델을 열 수 없음: 다운로드 파일과 모델 경로가 일치하는지 확인하세요. Windows에서
  경로에 한글이 포함된 경우 `Path(...).read_bytes()`로 읽어 `model_asset_buffer`에
  전달하면 MediaPipe의 경로 처리 문제를 피할 수 있습니다. `CHAPTER03`의 웹캠
  예제는 스크립트 폴더의 `models\face_landmarker.task`를 자동으로 사용합니다.
- `No matching distribution found`: Python 버전·64비트 여부와 해당 패키지의
  지원 플랫폼을 확인하세요.
- `pip check` 충돌: 올바른 가상환경을 지정했는지 확인하고 충돌하는 패키지를
  호환 버전으로 맞추세요.

`solutions`의 존재 자체가 속도나 정확도를 높이지는 않습니다. 모델, 입력 해상도,
실행 모드, 추적 설정과 하드웨어에 따라 달라집니다. 비교하려면 같은 입력 영상과
해상도, 얼굴 수, 설정, 장비에서 예열 후 FPS·프레임 지연·검출 품질을 측정하세요.
두 API의 모델과 설정이 동일하지 않을 수 있으므로 결과를 그대로 동등하다고 보면 안 됩니다.

## 참고 자료

- [MediaPipe Python 설정](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [Face Landmarker 사용법과 모델](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
