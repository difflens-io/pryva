from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


APP_NAME = "Pryva"
ENV_HOME = "PRYVA_HOME"


def default_data_dir() -> Path:
    configured = os.environ.get(ENV_HOME)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".pryva"


def default_alert_command() -> list[str]:
    return [
        "osascript",
        "-e",
        'display notification "{message}" with title "Pryva" sound name "Ping"',
    ]


@dataclass(frozen=True)
class ROI:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def from_value(cls, value: dict[str, Any] | None) -> "ROI | None":
        if not value:
            return None
        return cls(
            x=int(value["x"]),
            y=int(value["y"]),
            width=int(value["width"]),
            height=int(value["height"]),
        )

    def clamp(self, frame_width: int, frame_height: int) -> "ROI":
        x1 = max(0, min(frame_width, self.x))
        y1 = max(0, min(frame_height, self.y))
        x2 = max(x1, min(frame_width, self.x + self.width))
        y2 = max(y1, min(frame_height, self.y + self.height))
        return ROI(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0


@dataclass
class AppConfig:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror_preview: bool = True
    roi: ROI | None = None
    face_score_threshold: float = 0.85
    nms_threshold: float = 0.3
    top_k: int = 5000
    recognition_threshold: float = 0.363
    min_face_size: int = 48
    detect_every_n_frames: int = 2
    unknown_frames_to_alert: int = 8
    person_only_frames_to_alert: int = 12
    alert_cooldown_seconds: float = 10.0
    enable_person_fallback: bool = True
    show_preview: bool = True
    alert_command: list[str] = field(default_factory=default_alert_command)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AppConfig":
        data = dict(value)
        data["roi"] = ROI.from_value(data.get("roi"))
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["roi"] = asdict(self.roi) if self.roi else None
        return data

    def active_roi(self, frame_width: int, frame_height: int) -> ROI:
        roi = self.roi or ROI(0, 0, frame_width, frame_height)
        return roi.clamp(frame_width, frame_height)


def config_path(data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / "config.json"


def load_config(data_dir: Path | None = None) -> AppConfig:
    path = config_path(data_dir)
    if not path.exists():
        return AppConfig()
    with path.open("r", encoding="utf-8") as file:
        return AppConfig.from_dict(json.load(file))


def save_config(config: AppConfig, data_dir: Path | None = None) -> Path:
    path = config_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.chmod(path, 0o600)
    return path


def ensure_data_dirs(data_dir: Path | None = None) -> Path:
    root = data_dir or default_data_dir()
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "profiles").mkdir(parents=True, exist_ok=True)
    return root

