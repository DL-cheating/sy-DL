# 안경 착용 여부 이미지 테스트

`test_glasses.py`를 `sy-model/`에 두고, 두 ONNX 파일과 라이선스 파일을 `sy-model/models/`에 둔다. 사전학습 모델을 사용하므로 사진을 준비한 뒤 바로 실행할 수 있다.

| 경로 (`sy-model/` 기준) | 역할 |
| --- | --- |
| `sy-data/images/glasses_off/` | 정답 0 · 안경 미착용 사진 |
| `sy-data/images/glasses_on/` | 정답 1 · 안경 착용 사진 |
| `models/face_detection_yunet_2023mar.onnx` | 사진에서 얼굴 위치 검출 |
| `models/face_attrib_net.onnx` | 검출한 얼굴의 안경 착용 여부 분류 |
| `results/glasses_predictions.csv` | 사진 경로, 정답, 예측, 판정 상태, 정답 여부 |

## 실행 순서

PowerShell에서 프로젝트 최상위 폴더로 이동한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
```

현재 PC에는 가상환경과 패키지가 준비되어 있다. 새 PC에서는 모델 파일을 같은 위치에 복사하고, Python 3.13이 설치된 상태에서 다음 두 명령을 한 번 실행한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python==4.12.0.88
```

전체 사진을 테스트한다. 실행할 때마다 기본 결과 CSV를 갱신한다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sy-model\test_glasses.py
```

## 결과 읽기

얼굴이 하나이면 일반 안경과 선글라스의 모델 점수 중 큰 값을 `glasses_score`에 기록한다. 기준값 0.5 이상이면 `predicted_glasses=1`, 미만이면 `0`이다. 폴더명은 예측이 끝난 뒤 정답 대조에만 사용한다.

CSV에서 `correct=0`으로 필터링하면 오분류 사진의 경로를 볼 수 있다. `status`가 `no_face`(얼굴 미검출), `multiple_faces`(여러 얼굴), `unreadable`(읽기 실패)이면 예측과 정답 여부는 빈칸이다. 출력의 정확도 분모는 정답이 있고 모델이 판정한 사진 수다. 보류 건수는 따로 출력한다.

## 등록값과 비교하기

한 응시자의 사진 한 장 또는 그 사람만 담긴 폴더를 `--input`으로 지정하고, 사전에 등록한 착용 여부를 `--registered`로 전달한다. 아래 예시는 착용 사진 한 장을 미착용 등록값 `0`과 비교해 별도 CSV에 저장한다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sy-model\test_glasses.py --input ".\sy-model\sy-data\images\glasses_on\11_face-100_png_jpg.jpg" --registered 0 --output ".\sy-model\results\registration_example.csv"
```

이 테스트에서는 표의 가중치 ×10을 `weighted_mismatch = 10 × registration_mismatch`로 해석했다. 예측과 등록값이 다르면 10, 같으면 0이다. 등록값을 생략하거나 판정을 보류한 사진은 두 칸을 비워 둔다. 이 값은 등록 상태를 다시 확인할 사진을 찾는 용도다.

얼굴 검출과 안경 분류에는 다음 사전학습 모델을 사용한다. [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [FaceAttribNet ONNX](https://github.com/yakhyo/face-attribute)
