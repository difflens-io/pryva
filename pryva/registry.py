from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import default_data_dir, ensure_data_dirs


@dataclass(frozen=True)
class FaceProfile:
    name: str
    embeddings: np.ndarray
    path: Path


@dataclass(frozen=True)
class MatchResult:
    name: str | None
    score: float
    accepted: bool


class FaceRegistry:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = ensure_data_dirs(data_dir or default_data_dir())
        self.profile_dir = self.data_dir / "profiles"
        self._profiles: list[FaceProfile] | None = None

    def list_profiles(self) -> list[FaceProfile]:
        if self._profiles is None:
            self._profiles = self._load_profiles()
        return list(self._profiles)

    def add_profile(self, name: str, embeddings: list[np.ndarray]) -> Path:
        if not embeddings:
            raise ValueError("cannot create a profile without embeddings")
        slug = _slugify(name)
        path = self.profile_dir / f"{slug}.npz"
        normalized = np.vstack([normalize_feature(item) for item in embeddings]).astype(np.float32)
        np.savez_compressed(
            path,
            name=name,
            embeddings=normalized,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        os.chmod(path, 0o600)
        self._profiles = None
        return path

    def match(self, feature: np.ndarray, threshold: float) -> MatchResult:
        profiles = self.list_profiles()
        if not profiles:
            return MatchResult(name=None, score=0.0, accepted=False)

        probe = normalize_feature(feature)
        best_name: str | None = None
        best_score = -1.0
        for profile in profiles:
            scores = profile.embeddings @ probe
            score = float(np.max(scores))
            if score > best_score:
                best_score = score
                best_name = profile.name
        return MatchResult(
            name=best_name if best_score >= threshold else None,
            score=best_score,
            accepted=best_score >= threshold,
        )

    def _load_profiles(self) -> list[FaceProfile]:
        result: list[FaceProfile] = []
        for path in sorted(self.profile_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                name = str(data["name"])
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            result.append(
                FaceProfile(
                    name=name,
                    embeddings=np.vstack([normalize_feature(row) for row in embeddings]).astype(np.float32),
                    path=path,
                )
            )
        return result


def normalize_feature(feature: np.ndarray) -> np.ndarray:
    vector = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        return vector
    return vector / norm


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
    return slug.lower() or "profile"

