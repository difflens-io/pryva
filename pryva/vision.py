from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig
from .geometry import Box
from .model_store import ModelPaths


@dataclass(frozen=True)
class DetectedFace:
    box: Box
    score: float
    raw: np.ndarray


class FaceEngine:
    def __init__(self, model_paths: ModelPaths, config: AppConfig) -> None:
        self.config = config
        self.detector = _create_detector(model_paths.yunet, config)
        self.recognizer = _create_recognizer(model_paths.sface)

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        result = self.detector.detect(frame)
        faces = result[1] if isinstance(result, tuple) else result
        if faces is None:
            return []

        detected: list[DetectedFace] = []
        for row in np.asarray(faces, dtype=np.float32):
            x, y, w, h = row[:4]
            score = float(row[-1])
            box = Box(int(round(x)), int(round(y)), int(round(w)), int(round(h))).clamp(width, height)
            if box.width < self.config.min_face_size or box.height < self.config.min_face_size:
                continue
            detected.append(DetectedFace(box=box, score=score, raw=row))
        return detected

    def feature(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face.raw)
        feature = self.recognizer.feature(aligned)
        return np.asarray(feature, dtype=np.float32).reshape(-1)


def _create_detector(path: Path, config: AppConfig):
    if hasattr(cv2, "FaceDetectorYN_create"):
        return cv2.FaceDetectorYN_create(
            str(path),
            "",
            (320, 320),
            config.face_score_threshold,
            config.nms_threshold,
            config.top_k,
        )
    if hasattr(cv2, "FaceDetectorYN") and hasattr(cv2.FaceDetectorYN, "create"):
        return cv2.FaceDetectorYN.create(
            str(path),
            "",
            (320, 320),
            config.face_score_threshold,
            config.nms_threshold,
            config.top_k,
        )
    raise RuntimeError(
        "This OpenCV build does not expose FaceDetectorYN. Install opencv-contrib-python>=4.10."
    )


def _create_recognizer(path: Path):
    if hasattr(cv2, "FaceRecognizerSF_create"):
        return cv2.FaceRecognizerSF_create(str(path), "")
    if hasattr(cv2, "FaceRecognizerSF") and hasattr(cv2.FaceRecognizerSF, "create"):
        return cv2.FaceRecognizerSF.create(str(path), "")
    raise RuntimeError(
        "This OpenCV build does not expose FaceRecognizerSF. Install opencv-contrib-python>=4.10."
    )

