"""사람 박스의 위쪽을 확대해 작은 얼굴과 숙인 얼굴을 다시 찾는다."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from test_glasses import GlassesPredictor
from wrist_motion import MAX_PEOPLE, PersonDetector


def upper_region(box, frame_size):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    image_height, image_width = frame_size
    return (max(0, round(left - .10 * width)), max(0, round(top - .09 * height)),
            min(image_width, round(right + .10 * width)),
            min(image_height, round(top + .69 * height)))


def face_center(box):
    left, top, right, bottom = box
    return (left + right) / 2, (top + bottom) / 2


def contains(region, face):
    x, y = face_center(face)
    left, top, right, bottom = region
    return left <= x < right and top <= y < bottom


def covered_regions(regions, faces):
    if not regions or not faces:
        return set()
    invalid_cost = 10.0
    costs = np.full((len(regions), len(faces)), invalid_cost)
    for i, (left, top, right, bottom) in enumerate(regions):
        center_x = (left + right) / 2
        head_y = top + .36 * (bottom - top)
        for j, face in enumerate(faces):
            if contains(regions[i], face):
                x, y = face_center(face)
                costs[i, j] = abs(x - center_x) / (right - left) + abs(y - head_y) / (bottom - top)
    people, detections = linear_sum_assignment(costs)
    return {i for i, j in zip(people, detections) if costs[i, j] < invalid_cost}


def overlaps_face(first, second):
    l1, t1, r1, b1 = first
    l2, t2, r2, b2 = second
    intersection = max(0, min(r1, r2) - max(l1, l2)) * max(0, min(b1, b2) - max(t1, t2))
    smaller = min((r1 - l1) * (b1 - t1), (r2 - l2) * (b2 - t2))
    return intersection >= .5 * smaller


class GroupGlassesPredictor(GlassesPredictor):
    def __init__(self, models_dir):
        super().__init__(models_dir)
        self.detector.setScoreThreshold(.64)
        self.person_detector = PersonDetector(models_dir / "wrist")

    def detect_faces(self, image, max_side=1280, retry=True):
        candidates = sorted(self.face_detections(image, max_side), key=lambda result: -result[1])
        faces = [box for box, score in candidates if score >= .76][:MAX_PEOPLE]
        if len(faces) == MAX_PEOPLE:
            return faces

        regions = [upper_region(box, image.shape[:2]) for box in self.person_detector.boxes(image)]
        for box, score in candidates:
            if len(faces) == MAX_PEOPLE:
                break
            if score >= .76 or any(overlaps_face(box, other) for other in faces):
                continue
            if any(contains(region, box) for region in regions):
                faces.append(box)
            else:
                # 앞뒤 사람이 사람 검출에서 하나로 겹쳐도 얼굴 후보를 확대해 확인한다.
                confirmed = self.confirm_face(image, box)
                if confirmed is not None and not any(overlaps_face(confirmed, other) for other in faces):
                    faces.append(confirmed)

        found = covered_regions(regions, faces)
        for i, region in enumerate(regions):
            if len(faces) == MAX_PEOPLE:
                break
            if i in found:
                continue
            box = self.detect_in_region(image, region, faces)
            if box is not None:
                faces.append(box)

        if not faces and retry and min(max_side, max(image.shape[:2])) > 320:
            faces = [box for box, score in self.face_detections(image, 320) if score >= .76]
        return faces[:MAX_PEOPLE]

    def confirm_face(self, image, face):
        left, top, right, bottom = face
        pad_x, pad_y = right - left, bottom - top
        height, width = image.shape[:2]
        x, y = max(0, left - pad_x), max(0, top - pad_y)
        crop = image[y:min(height, bottom + pad_y), x:min(width, right + pad_x)]
        detections = sorted(self.face_detections(crop, 320, upscale=True), key=lambda result: -result[1])
        for (l, t, r, b), _ in detections:
            box = l + x, t + y, r + x, b + y
            if overlaps_face(face, box):
                return box
        return None

    def detect_in_region(self, image, region, existing):
        left, top, right, bottom = region
        if right - left < 8 or bottom - top < 8:
            return None
        crop = image[top:bottom, left:right]
        for side in (360, 480):
            detections = sorted(self.face_detections(crop, side, upscale=True), key=lambda result: -result[1])
            for (l, t, r, b), _ in detections:
                if min(r - l, b - t) < 12 or r - l > .78 * (right - left):
                    continue
                box = l + left, t + top, r + left, b + top
                if not any(overlaps_face(box, other) for other in existing):
                    return box
        return None
