"""웹캠에서 최대 6명의 안경 유무를 각각 표시한다. S는 프레임 저장, Q 또는 Esc는 종료."""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2


WEBCAM_DIR = Path(__file__).resolve().parent
MODEL_DIR = WEBCAM_DIR.parent / "sy-model"
sys.path.insert(0, str(MODEL_DIR))
from group_faces import GroupGlassesPredictor


WINDOW = "Glasses webcam test"
MAX_FACES = 6
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_face(display, box, prediction):
    left, top, right, bottom = box
    text = "ON (1)" if prediction else "OFF (0)"
    color = (100, 235, 120) if prediction else (40, 195, 255)
    cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
    (w, h), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    badge_height = h + baseline + 4
    badge_y = top - badge_height if top >= badge_height else top
    badge_x = max(0, min(left, display.shape[1] - w - 6))
    cv2.rectangle(display, (badge_x, badge_y), (badge_x + w + 6, badge_y + badge_height),
                  color, cv2.FILLED)
    cv2.putText(display, text, (badge_x + 3, badge_y + h + 2), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def annotate_faces(frame, predictor):
    boxes = predictor.detect_faces(frame, max_side=1280)
    total = len(boxes)
    if total > MAX_FACES:
        # 일곱 명 이상이면 원본 영상에서 얼굴 면적이 큰 여섯 명을 판정한다.
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        boxes = boxes[:MAX_FACES]

    display = cv2.copyMakeBorder(frame, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    on_count = 0
    detail = ""
    for box in boxes:
        prediction, score = predictor.predict_face(frame, box)
        draw_face(display, box, prediction)
        on_count += prediction
        if total == 1:
            detail = f"  |  Glasses score: {score:.2f}"

    shown = len(boxes)
    off_count = shown - on_count
    if not boxes:
        summary, label = "No face detected", "no_face"
    else:
        count_text = str(shown) if total == shown else f"{shown}/{total}"
        summary = f"Faces: {count_text}  |  ON: {on_count}  OFF: {off_count}{detail}"
        if shown == 1:
            label = "glasses_on" if on_count else "glasses_off"
        else:
            label = f"group_{on_count}on_{off_count}off"
    cv2.putText(display, summary, (10, frame.shape[0] + 23), FONT, 0.6,
                (245, 245, 245), 1, cv2.LINE_AA)
    return display, label


def save_frame(frame, label):
    directory = WEBCAM_DIR / "saved_frames"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{timestamp}_{label}.jpg"
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise OSError("프레임을 JPG로 변환할 수 없습니다.")
    encoded.tofile(path)
    print(f"프레임 저장: {path}", flush=True)


def run(camera_index):
    predictor = GroupGlassesPredictor(MODEL_DIR / "models")
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise OSError(f"카메라 {camera_index}번을 열 수 없습니다. 카메라 권한 또는 --camera 번호를 확인하세요.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        previous_time = perf_counter()
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise OSError("웹캠 영상을 읽을 수 없습니다. 카메라 연결과 다른 앱의 사용 여부를 확인하세요.")

            display, label = annotate_faces(frame, predictor)
            now = perf_counter()
            fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            cv2.putText(display, f"FPS {fps:.1f}   S: save   Q/Esc: quit", (10, frame.shape[0] + 48),
                        FONT, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("s"), ord("S")):
                try:
                    save_frame(frame, label)
                except (OSError, cv2.error) as error:
                    print(f"프레임 저장 실패: {error}", file=sys.stderr)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본 0)")
    try:
        run(parser.parse_args().camera)
    except (OSError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")
