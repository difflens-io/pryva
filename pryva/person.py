from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box


@dataclass(frozen=True)
class PersonDetection:
    box: Box
    score: float


class HogPersonDetector:
    def __init__(self, max_width: int = 640, min_score: float = 0.4) -> None:
        self.max_width = max_width
        self.min_score = min_score
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        height, width = frame.shape[:2]
        if height < 128 or width < 64:
            return []

        scale_factor = max(1.0, width / self.max_width)
        small = frame
        if scale_factor > 1.0:
            small = cv2.resize(frame, (int(width / scale_factor), int(height / scale_factor)))

        boxes, weights = self.hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
        )
        detections: list[PersonDetection] = []
        for (x, y, w, h), weight in zip(boxes, weights):
            score = float(np.asarray(weight).reshape(-1)[0])
            if score < self.min_score:
                continue
            box = Box(
                int(round(x * scale_factor)),
                int(round(y * scale_factor)),
                int(round(w * scale_factor)),
                int(round(h * scale_factor)),
            ).clamp(width, height)
            detections.append(PersonDetection(box=box, score=score))
        return detections

