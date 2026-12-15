# sy-DL 웹캠 테스트

GitHub에서 ZIP을 받았다면 압축을 풀고 `sy-model`과 `webcam`이 들어 있는 폴더에서 PowerShell을 연다.
웹캠 테스트에는 저장소에 있는 학습 가중치를 사용하며 학습용 사진이나 영상은 필요하지 않다.

## 최초 설치

Windows에서 Python 3.13을 설치한 뒤 다음을 실행한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python==4.12.0.88 onnxruntime==1.32.0 scipy==1.18.1
```

## 안경 착용과 상태 변화

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\test.py
```

사람별 착용 상태와 최근 착용·벗음 시각을 표시한다. 벗음은 착용 점수 0.20 이하의 유효 관측이 3초 이내에 세 번 들어오면 확정한다.
두 SCRFD 가중치가 기본 위치에 있으면 SCRFD 10G와 2.5G를 사용한다. 설치 전에는 저장소의 YuNet 검출기로 실행된다.

### SCRFD 10G와 2.5G 사용

InsightFace 사전학습 가중치는 [공식 배포 페이지](https://github.com/deepinsight/insightface/releases/tag/v0.7)에서 받는다. [InsightFace 모델 사용 조건](https://github.com/deepinsight/insightface#license)

| 배포 파일 | 압축 안의 검출 가중치 | 저장할 파일명 |
| --- | --- | --- |
| [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) | `det_10g.onnx` | `scrfd_10g.onnx` |
| [buffalo_m.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip) | `det_2.5g.onnx` | `scrfd_2.5g.onnx` |

두 파일을 `%LOCALAPPDATA%\sy-DL\research-models\`에 넣고 위 안경 웹캠 명령을 다시 실행한다. 다른 위치에 파일을 뒀다면 `--scrfd-model`과 `--scrfd-fallback`에 각 ONNX 파일 경로를 지정한다.

## 필기 여부

필기 웹캠을 처음 실행할 때 다음 패키지를 추가로 설치한다. 필기 가중치는 저장소에 들어 있다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install Pillow
.\.venv\Scripts\python.exe -X utf8 .\webcam\test_writing_efficientnet.py
```

두 웹캠 프로그램의 기본 카메라 번호는 `0`이다. 다른 카메라는 `--camera 1` 등으로 지정한다. `Q` 또는 `Esc`로 종료한다.
