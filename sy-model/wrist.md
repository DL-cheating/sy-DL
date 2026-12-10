# 웹캠 필기 후보 테스트

한 화면에서 최대 6명을 추적한다. 기본 모드에서는 왼팔과 오른팔의 자세와 손목 움직임을 각각 평가한다. 한쪽 팔이 필기 자세에 해당하는 동안 같은 손목이 움직이면 `writing: 1`을 표시한다. 반대 손을 들거나 화면 밖에 둬도 필기하는 손을 평가한다. `ID`는 화면 안에서 이어지는 추적 번호다. 화면에서 오래 사라지거나 사람이 겹치면 번호가 바뀔 수 있다.

| 경로 (프로젝트 루트 기준) | 역할 |
| --- | --- |
| `webcam/wrist_test.py` | 웹캠 실행, 사람별 번호·손목 위치·판정 표시 |
| `sy-model/wrist_motion.py` | 사람 검출, RTMPose-s 추론, 프레임 간 추적과 이동 판정 |
| `sy-model/writing_pose.py`, `sy-model/models/wrist/writing_pose.npz` | 어깨·팔꿈치·손목 배치로 필기 자세 후보 판정 |
| `sy-model/models/wrist/yolox-tiny-person.onnx` | YOLOX-tiny 사람 검출 모델 |
| `sy-model/models/wrist/rtmpose-s.onnx` | COCO 형식 17관절을 출력하는 RTMPose-s Body7 모델 |

## 실행

현재 PC에는 모델과 라이브러리가 준비되어 있다. 다른 프로그램이 카메라를 사용 중이면 해당 창을 닫는다. 양쪽 어깨와 필기하는 쪽의 팔꿈치·손목이 보이도록 웹캠을 맞춘 뒤 PowerShell에서 실행한다.

```powershell
cd "$env:USERPROFILE\Desktop\sy-DL"
.\.venv\Scripts\python.exe -X utf8 .\webcam\wrist_test.py
```

새 PC에서는 프로젝트 루트에서 다음 명령으로 환경을 한 번 준비한 뒤 위 명령을 실행한다.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python==4.12.0.88 onnxruntime==1.32.0 scipy==1.18.1
```

다른 카메라는 `--camera 1`처럼 번호를 지정한다. `Q` 또는 `Esc`를 누르면 종료된다.

## 화면 읽기

| 화면 표시 | 의미 |
| --- | --- |
| `ID 2  writing: 1` | 2번의 한쪽 이상 팔에서 필기 자세와 같은 쪽 손목의 움직임이 모두 확인됐다. |
| `ID 2  writing: 0` | 두 팔을 모두 확인했고 필기 자세에서 기준을 넘긴 손목 움직임이 없었다. |
| `ID 2  writing: ?` | 필기 후보가 아직 확인되지 않았고, 관절 일부가 가려졌거나 관찰 시간이 짧다. |

각 손목 위치를 어깨 중심·방향·너비에 맞춰 보정한다. 최근 세 프레임의 중앙값으로 한 프레임만 튀는 좌표를 걸러낸 뒤, 최근 0.80초 안에 손목이 얼마나 이동했는지 본다. 처음 필기 자세를 잡거나 가려졌던 손이 다시 보이면 새로 관찰한다.

기본 이동 기준은 **어깨너비의 2.5%와 원본 영상의 1.5픽셀 중 큰 값**이다. 예를 들어 어깨너비가 100픽셀이면 보정한 손목 좌표가 2.5픽셀 이상 움직여야 한다. 더 민감하게 시험하려면 아래처럼 두 기준을 낮춘다. 가만히 있는 손에도 반응하면 수치를 다시 높인다.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\webcam\wrist_test.py --threshold 0.018 --min-pixels 1.0
```

일곱 명 이상이 검출되면 화면에서 사람 박스 면적이 큰 여섯 명을 처리한다. 기존 손목 이동 표시(`wrist: 0/1`)는 같은 실행 명령 끝에 `--motion-only`를 붙여 사용할 수 있다.

필기 사진만으로 학습한 실험 모델이다. 필기와 유사한 자세로 종이를 넘길 때도 `1`이 뜰 수 있고, 손가락 위주로 작게 쓰면 `0`이 뜰 수 있다. 실제 비필기 행동에 대한 웹캠 오탐률은 아직 측정 전이다.

## 가중치 출처

두 가중치는 OpenMMLab의 ONNX 배포본에서 각각 `end2end.onnx`를 꺼내 위 파일명으로 저장한 것이다. 사람을 먼저 검출한 뒤 최대 여섯 사람의 영역을 한 번에 RTMPose-s에 입력한다. [RTMPose 공식 프로젝트](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) · [RTMPose-s Body7 ONNX 배포본](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip) · [YOLOX-tiny HumanArt ONNX 배포본](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip)
