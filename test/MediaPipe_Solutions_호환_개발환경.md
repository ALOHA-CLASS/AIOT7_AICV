# MediaPipe Solutions 호환 개발환경 가이드

## 어떤 환경인가요?

기존 `mp.solutions` 코드와 Tasks API를 모두 사용할 수 있도록 MediaPipe
`0.10.21`을 사용하는 환경입니다. Windows 64비트와 Python 3.12 기준이며,
현재 [`test6.py`](./test6.py)를 수정하지 않고 실행할 때 사용합니다.

> 이 버전에서 두 API의 기본 동작을 확인했지만, 이후 버전의 모든 Tasks 기능과
> 동일하다는 뜻은 아닙니다. 새 Tasks 프로젝트는
> [Tasks 개발환경](./MediaPipe_Tasks_개발환경.md)을 별도로 사용하세요.

## 1. Python과 가상환경 준비

프로젝트 루트의 PowerShell에서 Python을 확인합니다.

```powershell
py -3.12 --version
```

Python 3.12 64비트가 없다면 설치하세요. 다른 프로젝트의 패키지를 변경하지 않도록
전용 가상환경을 만듭니다. 이미 `test\.venv`가 있다면 새로 만들지 않고 해당 환경이
이 프로젝트 전용인지 확인한 다음 설치 단계로 이동하세요.

```powershell
py -3.12 -m venv test\.venv
```

이하 명령은 활성화 없이 가상환경의 Python을 직접 사용합니다. VS Code에서 실행할
때는 **Python: Select Interpreter**에서 `test\.venv\Scripts\python.exe`를 선택하세요.

## 2. 패키지 설치

```powershell
.\test\.venv\Scripts\python.exe -m pip install -r test\requirements-beauty-camera.txt
.\test\.venv\Scripts\python.exe -m pip check
```

[`requirements-beauty-camera.txt`](./requirements-beauty-camera.txt)는
`mediapipe==0.10.21`, `numpy<2`, `opencv-contrib-python<4.12`, Pillow를
지정합니다. NumPy 2와 최신 OpenCV 조합을 무조건 설치하면 이 MediaPipe 버전의
의존성과 충돌할 수 있습니다. 같은 `cv2`를 제공하는 `opencv-python`을 별도로
중복 설치하지 마세요. 설치 후 `No broken requirements found.`를 확인합니다.

## 3. 두 API 확인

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

with mp.solutions.face_mesh.FaceMesh(refine_landmarks=True) as mesh:
    result = mesh.process(np.zeros((480, 640, 3), dtype=np.uint8))
    print("Solutions FaceMesh initialized and processed a frame")
'@ | .\test\.venv\Scripts\python.exe -
```

`MediaPipe: 0.10.21`, `solutions: True`와 Tasks 클래스가 표시되어야 합니다.
위 검은 이미지 검사는 카메라를 사용하지 않습니다. Tasks의 실제 추론에는 별도
`.task` 모델 파일이 필요하며 다운로드와 실행 예제는
[Tasks 가이드](./MediaPipe_Tasks_개발환경.md#4-face-landmarker-모델과-추론-확인)를
참고하세요. 이 환경에서는 해당 예제의 Python 경로를
`.\test\.venv\Scripts\python.exe`로 바꿉니다.

## 4. 기존 뷰티 카메라 실행

웹캠을 연결한 다음 프로젝트 루트에서 실행합니다.

```powershell
.\test\.venv\Scripts\python.exe .\test\test6.py
```

`웹캠 연결에 실패했습니다`가 나오면 다른 프로그램의 카메라 사용 여부, Windows
카메라 권한 및 장치 연결을 확인하세요.

## 5. 호환성 오류의 원인과 해결

`AttributeError: module 'mediapipe' has no attribute 'solutions'`는 코드가
기존 Solutions API를 요구하는데, 실행한 MediaPipe에 그 속성이 없을 때 발생합니다.
실제로 확인한 `1.4.0`에는 `mp.solutions`가 없고 `0.10.21`에는 있습니다.
패키지가 설치되어 있다는 사실만으로 이전 API의 존재가 보장되지는 않습니다.

1. 위 확인 명령의 `sys.executable`, MediaPipe 버전, `solutions` 출력을 확인합니다.
2. 터미널과 VS Code가 같은 `test\.venv`를 사용하는지 확인합니다.
3. 현재 폴더에 패키지와 이름이 같은 `mediapipe.py` 또는 `mediapipe` 폴더가
   있어 실제 패키지를 가리지 않는지 확인합니다. 경로는 다음으로 확인할 수 있습니다.

   ```powershell
   .\test\.venv\Scripts\python.exe -c "import mediapipe; print(mediapipe.__file__)"
   ```
4. 여전히 문제가 있으면 위의 요구사항 설치 및 `pip check` 명령을 다시 실행하세요.
   `No matching distribution found`라면 Python 3.12 64비트와 패키지 지원 플랫폼을
   확인하세요.

## 6. 성능에 대한 오해

`solutions`가 있다고 해서 자동으로 빠르거나 정확해지는 것은 아닙니다. 비교 결과는
사용 모델, 입력 크기, 얼굴 수, 실행 모드, 추적 설정, 장치에 따라 달라집니다.
실제 선택은 동일 영상·해상도·장비와 유사한 설정에서 예열 후 FPS, 프레임 지연과
검출 품질을 측정해 결정하세요. Tasks와 Solutions는 모델이나 설정이 다를 수 있어
무조건 1:1 비교할 수 없습니다.

## 참고 자료

- [MediaPipe Python 설정](https://developers.google.com/edge/mediapipe/solutions/setup_python)
- [Face Landmarker 사용법과 모델](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
