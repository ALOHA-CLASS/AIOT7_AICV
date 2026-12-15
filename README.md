# AIOT7_AICV

## 뷰티 카메라 실행 (Windows)

`test\test6.py`는 MediaPipe의 기존 `solutions` API를 사용합니다. Python 3.12로
별도 가상환경을 만들고 필요한 패키지를 설치한 뒤 실행하세요.

```powershell
py -3.12 -m venv test\.venv
.\test\.venv\Scripts\python.exe -m pip install -r test\requirements-beauty-camera.txt
.\test\.venv\Scripts\python.exe test\test6.py
```

VS Code에서 실행할 때도 `test\.venv\Scripts\python.exe`를 Python 인터프리터로 선택하세요.

### 보정과 메이크업

- **피부 보정**: 이마까지 보정 영역을 확장하고 볼에서 추정한 피부색에 맞춰
  피부 결, 국소적인 명암 차이와 톤을 부드럽게 보정합니다.
  눈·눈썹·입술·콧구멍은 피부 보정에서 제외합니다.
- **뷰티 메이크업 모드**: `끄기`(기본값), `내추럴`, `글램` 중 선택합니다.
  립 컬러·블러셔·아이섀도를 함께 적용하며 **메이크업 강도**로 조절합니다.
  입 안쪽과 눈 안쪽은 색칠하지 않고 얼굴 크기 조절도 함께 따라갑니다.
- **초기화**: 기존 보정 기본값으로 돌아가며 메이크업은 꺼집니다.
- 영상과 상태 표시줄의 FPS 출력·계산은 주석 처리되어 있습니다.

기존 밝기·채도·웜톤 슬라이더는 얼굴이 검출된 프레임 전체에 적용됩니다.
피부 보정과 메이크업은 검출된 한 얼굴에만 적용됩니다. 얼굴이 너무 작거나
가려져 검출되지 않으면 효과를 적용하지 않습니다. 이마 확장은 랜드마크에
기반한 추정이므로 앞머리, 강한 역광, 극단적인 측면 얼굴에서는 경계가
부정확할 수 있습니다.

웹캠 없이 피부색·이마·기울어진 얼굴·메이크업 보호 영역을 검증하려면:

```powershell
.\test\.venv\Scripts\python.exe -m unittest discover -s test -p test_beauty_camera.py -v
```

### CHAPTER03 Tasks 뷰티 카메라

`CHAPTER03\07.실시간 웹캠 보정\08.실시간 뷰티 카메라.py`는 위의 `test6.py`와
다른 MediaPipe Tasks 예제입니다. `CHAPTER03` 가상환경에서 실행합니다.

```powershell
.\CHAPTER03\.venv\Scripts\python.exe ".\CHAPTER03\07.실시간 웹캠 보정\08.실시간 뷰티 카메라.py"
```

원본 캠, 보정 캠, 컨트롤러가 별도 창으로 열립니다. 컨트롤러에서 각 캠과 FPS를
표시하거나 숨길 수 있으며, 캠 창의 닫기 버튼으로 숨긴 창도 다시 표시할 수
있습니다. 컨트롤러를 닫으면 프로그램이 종료됩니다. FPS는 보정 캠 화면에만
표시되며 저장되는 사진에는 포함되지 않습니다.