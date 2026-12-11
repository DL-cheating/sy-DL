"""웹캠에서 최대 6명의 필기를 판정하고 카메라 원본을 녹화한다."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import cv2
from PIL import Image
import torch

from camera_recorder import RecordingCamera

MODEL_DIR = Path(__file__).resolve().parents[1] / "sy-model"
sys.path.insert(0, str(MODEL_DIR))

from train_writing_images import OUTPUT_DIR, build_backbone, build_image_transform, extract_embeddings, score_writing
from wrist_motion import BodyPose, PeopleTracker, WINDOW_SEC
from writing_feedback import WritingFeatures
from writing_live_fusion import BUNDLE_NAME, DECISION_THRESHOLD, POSE_FILES, load_bundle

WINDOW = "Writing Test (0 / 1)"
MODEL_NAME = "efficientnet_b0"
CAMERA_SAMPLE_INTERVAL = 1 / 8
MAX_HISTORY_FRAMES = 4


def latest_checkpoint(*, require_fusion=False):
    checkpoints = OUTPUT_DIR.glob(f"*/{MODEL_NAME}.pt")
    return max((path for path in checkpoints if path.is_file()
                and (not require_fusion or path.with_name(BUNDLE_NAME).is_file())), default=None)


class WritingPredictor:
    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["model"] != MODEL_NAME:
            raise ValueError(f"EfficientNet-B0 체크포인트를 지정하세요: {checkpoint_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = build_backbone(MODEL_NAME, pretrained=False)
        self.model.load_state_dict(checkpoint["backbone_state_dict"])
        self.model.to(self.device)
        self.transform = build_image_transform(checkpoint["image_size"])
        self.head = checkpoint["head"]
        self.threshold = checkpoint["threshold"]

    def predict(self, frame):
        return self.predict_many([frame])[0]

    @torch.inference_mode()
    def scores(self, frames):
        if not frames:
            return []
        images = torch.stack([
            self.transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            for frame in frames
        ])
        features = extract_embeddings(self.model, (images,), self.device)
        return score_writing(features, self.head).tolist()

    def predict_many(self, frames):
        return [int(score >= self.threshold) for score in self.scores(frames)]


def person_crops(frame, boxes):
    height = frame.shape[0]
    # 박스 아래를 조금 더 포함해 사람 앞 책상과 손이 잘리지 않게 한다.
    return [
        frame[top:min(height, bottom + round(0.15 * (bottom - top))), left:right]
        for left, top, right, bottom in boxes.round().astype(int)
    ]


def annotate_people(frame, detector, predictor):
    boxes = detector.boxes(frame).round().astype(int)
    if not len(boxes):
        return frame

    labels = predictor.predict_many(person_crops(frame, boxes))
    return draw_labels(frame, boxes, labels)


def draw_labels(frame, boxes, labels):
    height, width = frame.shape[:2]
    display = frame.copy()
    for (left, top, right, bottom), label in zip(boxes, labels):
        color = (90, 230, 120) if label else (235, 235, 235)
        cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)
        x, y = min(left, max(0, width - 29)), min(top, max(0, height - 29))
        cv2.rectangle(display, (x, y), (x + 28, y + 28), color, cv2.FILLED)
        cv2.putText(display, str(label), (x + 7, y + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (25, 25, 25), 2, cv2.LINE_AA)
    return display


def sampled_window(history):
    """처리가 밀려도 카메라의 최근 0.8초에서 여러 시점의 프레임을 고른다."""
    if len(history) <= MAX_HISTORY_FRAMES:
        return tuple(history)
    last = len(history) - 1
    return tuple(history[round(i * last / (MAX_HISTORY_FRAMES - 1))] for i in range(MAX_HISTORY_FRAMES))


class WebcamWritingPredictor:
    def __init__(self, checkpoint):
        self.body_fusion, self.whole_fusion, self.decision = load_bundle(checkpoint)
        self.image = WritingPredictor(checkpoint)
        self.body = BodyPose(pose_filename=POSE_FILES[0])
        self.whole = BodyPose(pose_filename=POSE_FILES[1])

    def predict_window(self, window):
        tracker = PeopleTracker()
        motion = WritingFeatures()
        for timestamp, frame in window:
            boxes = self.body.boxes(frame)
            ids = tracker.track_boxes(boxes, timestamp)
            if len(boxes):
                whole_points, whole_scores = self.whole.joints(frame, boxes)
                movement = motion.update([(ident, None) for ident in ids], whole_points, whole_scores, timestamp)
            else:
                motion.update([], [], [], timestamp)

        if not len(boxes):
            return frame
        image_scores = self.image.scores(person_crops(frame, boxes))
        body_points, body_scores = self.body.joints(frame, boxes)
        labels = []
        for visual, body_points_i, body_scores_i, whole_points_i, whole_scores_i, movement_i in zip(
            image_scores, body_points, body_scores, whole_points, whole_scores, movement,
        ):
            votes = (
                int(visual >= self.image.threshold),
                self.body_fusion.predict(visual, body_points_i, body_scores_i)[0],
                self.whole_fusion.predict(visual, whole_points_i, whole_scores_i)[0],
            )
            labels.append(self.decision.predict(None if movement_i is None else movement_i[0], votes))
        return draw_labels(frame, boxes.round().astype(int), labels)


def run_webcam(predictor, camera_index):
    history = deque()
    last_submission = float("-inf")
    window_opened = False
    display = future = None
    try:
        with ThreadPoolExecutor(max_workers=1) as worker, RecordingCamera(camera_index) as camera:
            while True:
                frame, timestamp = camera.read()
                while history and timestamp - history[0][0] > WINDOW_SEC:
                    history.popleft()
                if not history or timestamp - history[-1][0] >= CAMERA_SAMPLE_INTERVAL:
                    history.append((timestamp, frame))

                if future is not None and future.done():
                    display = future.result()
                    future = None
                if future is None and len(history) >= 3 and history[-1][0] > last_submission:
                    last_submission = history[-1][0]
                    future = worker.submit(predictor.predict_window, sampled_window(history))

                cv2.imshow(WINDOW, frame if display is None else display)
                window_opened = True
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if window_opened:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="카메라 번호 (기본 0)")
    parser.add_argument("--model", type=Path, help="EfficientNet-B0 체크포인트 (기본: 가장 최근의 결합 모델이 있는 체크포인트)")
    args = parser.parse_args()

    checkpoint_path = args.model if args.model is not None else latest_checkpoint(require_fusion=True)
    if checkpoint_path is None or not checkpoint_path.is_file():
        location = checkpoint_path if checkpoint_path is not None else OUTPUT_DIR
        parser.error(f"학습된 EfficientNet-B0 또는 짝을 이루는 결합 모델을 찾을 수 없습니다: {location}")

    try:
        cv2.setNumThreads(1)
        predictor = WebcamWritingPredictor(checkpoint_path)
        print(f"모델: {checkpoint_path.resolve()} | 필기 판정 기준: {DECISION_THRESHOLD}")
        print("웹캠 창에서 Q 또는 Esc를 누르면 종료합니다.")
        run_webcam(predictor, args.camera)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"웹캠 테스트 실패: {error}\n")


if __name__ == "__main__":
    main()
