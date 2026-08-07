from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .alert import AlertManager
from .config import AppConfig, ROI, load_config, save_config
from .geometry import Box
from .model_store import ensure_models
from .person import HogPersonDetector, PersonDetection
from .registry import FaceRegistry, MatchResult
from .vision import DetectedFace, FaceEngine


@dataclass(frozen=True)
class FaceObservation:
    face: DetectedFace
    match: MatchResult
    absolute_box: Box

    @property
    def is_known(self) -> bool:
        return self.match.accepted


@dataclass(frozen=True)
class RuntimeState:
    faces: list[FaceObservation]
    persons: list[PersonDetection]
    unknown_present: bool
    person_only_present: bool
    status: str


def parse_source(source: str | None, camera_index: int) -> int | str:
    if source is None:
        return camera_index
    stripped = source.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def open_capture(source: int | str, config: AppConfig) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(source)
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video source: {source}")
    return capture


def select_roi(data_dir: Path, camera_index: int | None = None, source: str | None = None) -> Path:
    config = load_config(data_dir)
    if camera_index is not None:
        config.camera_index = camera_index
    capture_source = parse_source(source, config.camera_index)
    capture = open_capture(capture_source, config)
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("cannot read a frame from the camera")
        if config.mirror_preview and isinstance(capture_source, int):
            frame = cv2.flip(frame, 1)
        rect = cv2.selectROI("Pryva ROI", frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("Pryva ROI")
        x, y, width, height = [int(value) for value in rect]
        if width <= 0 or height <= 0:
            config.roi = None
            print("ROI cleared; Pryva will monitor the full frame.")
        else:
            config.roi = ROI(x=x, y=y, width=width, height=height)
            print(f"ROI saved: x={x}, y={y}, width={width}, height={height}")
        return save_config(config, data_dir)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def enroll_face(
    data_dir: Path,
    name: str,
    samples: int,
    camera_index: int | None = None,
    source: str | None = None,
) -> Path:
    config = load_config(data_dir)
    if camera_index is not None:
        config.camera_index = camera_index
    paths = ensure_models(data_dir)
    engine = FaceEngine(paths, config)
    registry = FaceRegistry(data_dir)
    capture_source = parse_source(source, config.camera_index)
    capture = open_capture(capture_source, config)
    collected: list[np.ndarray] = []
    last_sample_at = 0.0

    print("Keep one authorized face inside the ROI. Press q or Esc to cancel.")
    try:
        while len(collected) < samples:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("cannot read a frame from the camera")
            if config.mirror_preview and isinstance(capture_source, int):
                frame = cv2.flip(frame, 1)
            roi, crop = _crop_roi(frame, config)
            faces = engine.detect(crop)
            chosen = max(faces, key=lambda item: item.box.area) if faces else None
            now = time.monotonic()
            if chosen and now - last_sample_at >= 0.15:
                collected.append(engine.feature(crop, chosen))
                last_sample_at = now

            preview = frame.copy()
            _draw_roi(preview, roi)
            if chosen:
                _draw_box(preview, chosen.box.offset(roi.x, roi.y), (0, 180, 0), f"sample {len(collected)}/{samples}")
            _draw_banner(preview, f"Pryva enroll: {len(collected)}/{samples}")
            cv2.imshow("Pryva Enroll", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                raise KeyboardInterrupt("enrollment canceled")
        path = registry.add_profile(name, collected)
        print(f"profile saved: {path}")
        return path
    finally:
        capture.release()
        cv2.destroyAllWindows()


def run_guard(
    data_dir: Path,
    camera_index: int | None = None,
    source: str | None = None,
    preview: bool | None = None,
) -> None:
    config = load_config(data_dir)
    if camera_index is not None:
        config.camera_index = camera_index
    if preview is not None:
        config.show_preview = preview

    paths = ensure_models(data_dir)
    engine = FaceEngine(paths, config)
    registry = FaceRegistry(data_dir)
    alert = AlertManager(config)
    person_detector = HogPersonDetector() if config.enable_person_fallback else None
    capture_source = parse_source(source, config.camera_index)
    capture = open_capture(capture_source, config)

    if not registry.list_profiles():
        print("No authorized profiles registered. Every detected face will be treated as unknown.")

    frame_index = 0
    unknown_streak = 0
    person_only_streak = 0
    state = RuntimeState([], [], False, False, "starting")

    print("Pryva is running. Press q or Esc in the preview window to stop.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if isinstance(capture_source, str):
                    break
                raise RuntimeError("cannot read a frame from the camera")

            if config.mirror_preview and isinstance(capture_source, int):
                frame = cv2.flip(frame, 1)

            if frame_index % max(1, config.detect_every_n_frames) == 0:
                roi, crop = _crop_roi(frame, config)
                state = _analyze_frame(crop, roi, engine, registry, person_detector, config)
                unknown_streak = unknown_streak + 1 if state.unknown_present else 0
                person_only_streak = person_only_streak + 1 if state.person_only_present else 0

                if unknown_streak >= config.unknown_frames_to_alert:
                    alert.trigger("unknown", "Unknown face detected in the protected area")
                elif person_only_streak >= config.person_only_frames_to_alert:
                    alert.trigger("person_only", "Possible person detected in the protected area")

            if config.show_preview:
                preview_frame = frame.copy()
                roi, _ = _crop_roi(preview_frame, config)
                _draw_state(preview_frame, roi, state)
                cv2.imshow("Pryva Guard", preview_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            else:
                if frame_index % 60 == 0:
                    print(f"status={state.status}")

            frame_index += 1
    finally:
        capture.release()
        cv2.destroyAllWindows()


def _analyze_frame(
    crop: np.ndarray,
    roi: ROI,
    engine: FaceEngine,
    registry: FaceRegistry,
    person_detector: HogPersonDetector | None,
    config: AppConfig,
) -> RuntimeState:
    faces = []
    for face in engine.detect(crop):
        feature = engine.feature(crop, face)
        match = registry.match(feature, config.recognition_threshold)
        faces.append(FaceObservation(face=face, match=match, absolute_box=face.box.offset(roi.x, roi.y)))

    persons: list[PersonDetection] = []
    if person_detector and not faces:
        persons = [
            PersonDetection(box=item.box.offset(roi.x, roi.y), score=item.score)
            for item in person_detector.detect(crop)
        ]

    unknown_present = any(not face.is_known for face in faces)
    person_only_present = bool(persons) and not faces
    if unknown_present:
        status = "unknown"
    elif person_only_present:
        status = "person_only"
    elif any(face.is_known for face in faces):
        status = "known"
    else:
        status = "clear"
    return RuntimeState(
        faces=faces,
        persons=persons,
        unknown_present=unknown_present,
        person_only_present=person_only_present,
        status=status,
    )


def _crop_roi(frame: np.ndarray, config: AppConfig) -> tuple[ROI, np.ndarray]:
    height, width = frame.shape[:2]
    roi = config.active_roi(width, height)
    if roi.is_empty():
        roi = ROI(0, 0, width, height)
    return roi, frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]


def _draw_state(frame: np.ndarray, roi: ROI, state: RuntimeState) -> None:
    _draw_roi(frame, roi)
    for observation in state.faces:
        if observation.is_known:
            color = (40, 190, 80)
            label = f"known:{observation.match.name} {observation.match.score:.2f}"
        else:
            color = (40, 40, 220)
            label = f"unknown {observation.match.score:.2f}"
        _draw_box(frame, observation.absolute_box, color, label)
    for person in state.persons:
        _draw_box(frame, person.box, (0, 170, 255), f"person {person.score:.2f}")
    _draw_banner(frame, f"Pryva status: {state.status}")


def _draw_roi(frame: np.ndarray, roi: ROI) -> None:
    cv2.rectangle(frame, (roi.x, roi.y), (roi.x + roi.width, roi.y + roi.height), (255, 160, 40), 2)


def _draw_box(frame: np.ndarray, box: Box, color: tuple[int, int, int], label: str) -> None:
    cv2.rectangle(frame, (box.x, box.y), (box.right, box.bottom), color, 2)
    text_y = max(20, box.y - 6)
    cv2.putText(frame, label, (box.x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def _draw_banner(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (20, 20, 20), -1)
    cv2.putText(frame, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 2, cv2.LINE_AA)

