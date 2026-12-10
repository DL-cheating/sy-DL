"""최대 6명의 필기 후보를 표시한다. 손목 이동만 보려면 --motion-only를 지정한다."""

import argparse
import sys
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sy-model"))
from wrist_motion import BodyPose, DEFAULT_MIN_PIXELS, DEFAULT_MOVEMENT, MIN_SCORE, PeopleTracker
from writing_pose import WritingPose


WINDOW = "Wrist monitor"
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {0: (130, 230, 135), 1: (40, 175, 255), None: (205, 205, 205)}


def draw_person(display, box, joints, scores, ident, state, signal="wrist"):
    h, w = display.shape[:2]
    left, top, right, bottom = box.round().astype(int)
    color = COLORS[state]
    cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
    for elbow, wrist in ((7, 9), (8, 10)):
        if scores[wrist] >= MIN_SCORE:
            pt = tuple(joints[wrist].round().astype(int))
            if scores[elbow] >= MIN_SCORE:
                cv2.line(display, tuple(joints[elbow].round().astype(int)), pt, color, 2, cv2.LINE_AA)
            cv2.circle(display, pt, 5, color, -1, cv2.LINE_AA)
    value = "?" if state is None else str(state)
    text = f"ID {ident}  {signal}: {value}"
    (tw, th), base = cv2.getTextSize(text, FONT, 0.56, 2)
    badge_h = th + base + 6
    x = max(0, min(left, w - tw - 8))
    y = max(0, min(top - badge_h if top >= badge_h else top, h - badge_h))
    cv2.rectangle(display, (x, y), (x + tw + 8, y + badge_h), color, cv2.FILLED)
    cv2.putText(display, text, (x + 4, y + th + 2), FONT, 0.56, (16, 16, 16), 2, cv2.LINE_AA)


def render(frame, model, tracker, now, writing_model=None):
    boxes = model.boxes(frame)
    points, scores = model.joints(frame, boxes) if len(boxes) else ([], [])
    pose_states = None
    signal, legend = "wrist", "0 still   1 moving"
    if writing_model is not None:
        pose_states = [writing_model.predict_joints(j, s) for j, s in zip(points, scores)]
        signal, legend = "writing", "0 no writing detected   1 possible writing"
    states = tracker.update(boxes, points, scores, now, pose_states=pose_states)
    display = frame.copy()
    for box, joints, confidence, (ident, state) in zip(boxes, points, scores, states):
        draw_person(display, box, joints, confidence, ident, state, signal)
    display = cv2.copyMakeBorder(display, 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    hint = f"People: {len(states)}   {legend}   ? unconfirmed   Q/Esc quit"
    cv2.putText(display, hint, (8, frame.shape[0] + 25), FONT, 0.54,
                (245, 245, 245), 1, cv2.LINE_AA)
    return display


def run(camera_index, threshold, motion_only=False, min_pixels=DEFAULT_MIN_PIXELS):
    model = BodyPose()
    writing_model = None if motion_only else WritingPose.load()
    tracker = PeopleTracker(threshold, min_pixels)
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise OSError(f"웹캠 {camera_index}번을 열 수 없습니다. 카메라 사용 권한과 --camera 번호를 확인하세요.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise OSError("카메라 프레임을 읽을 수 없습니다. 다른 웹캠 프로그램과 연결 상태를 확인하세요.")
            cv2.imshow(WINDOW, render(frame, model, tracker, monotonic(), writing_model))
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--motion-only", action="store_true", help="기존 손목 이동만 표시")
    parser.add_argument("--threshold", type=float, default=DEFAULT_MOVEMENT,
                        help="어깨너비 대비 손목 이동 비율 (기본 %(default)s, 작을수록 민감)")
    parser.add_argument("--min-pixels", type=float, default=DEFAULT_MIN_PIXELS,
                        help="작게 보이는 사람에게 적용할 최소 이동 픽셀 (기본 %(default)s)")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold 값은 0보다 큰 유한한 수여야 합니다.")
    if not np.isfinite(args.min_pixels) or args.min_pixels <= 0:
        parser.error("--min-pixels 값은 0보다 큰 유한한 수여야 합니다.")
    try:
        run(args.camera, args.threshold, args.motion_only, args.min_pixels)
    except (OSError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")
