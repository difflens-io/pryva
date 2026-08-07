from __future__ import annotations

import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

from .config import default_data_dir, ensure_data_dirs


YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

MODEL_URLS = {
    YUNET_MODEL: [
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ],
    SFACE_MODEL: [
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    ],
}

MIN_BYTES = {
    YUNET_MODEL: 200_000,
    SFACE_MODEL: 30_000_000,
}


@dataclass(frozen=True)
class ModelPaths:
    yunet: Path
    sface: Path


def model_dir(data_dir: Path | None = None) -> Path:
    return ensure_data_dirs(data_dir or default_data_dir()) / "models"


def model_paths(data_dir: Path | None = None) -> ModelPaths:
    root = model_dir(data_dir)
    return ModelPaths(yunet=root / YUNET_MODEL, sface=root / SFACE_MODEL)


def missing_models(data_dir: Path | None = None) -> list[Path]:
    paths = model_paths(data_dir)
    result = []
    for path in [paths.yunet, paths.sface]:
        if not path.exists() or path.stat().st_size < MIN_BYTES[path.name]:
            result.append(path)
    return result


def download_models(data_dir: Path | None = None, force: bool = False) -> ModelPaths:
    root = model_dir(data_dir)
    for filename, urls in MODEL_URLS.items():
        dest = root / filename
        if dest.exists() and dest.stat().st_size >= MIN_BYTES[filename] and not force:
            print(f"model exists: {dest}")
            continue
        _download_with_fallback(urls, dest)
    return model_paths(data_dir)


def ensure_models(data_dir: Path | None = None, auto_download: bool = False) -> ModelPaths:
    if auto_download:
        return download_models(data_dir)
    missing = missing_models(data_dir)
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Pryva model files are missing. Run `python -m pryva download-models` first:\n"
            f"{missing_text}"
        )
    return model_paths(data_dir)


def _download_with_fallback(urls: list[str], dest: Path) -> None:
    errors: list[str] = []
    for url in urls:
        try:
            _download(url, dest)
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
            errors.append(f"{url}: {exc}")
            dest.with_suffix(dest.suffix + ".tmp").unlink(missing_ok=True)
            time.sleep(1)
    raise RuntimeError("all model download attempts failed:\n" + "\n".join(errors))


def _download(url: str, dest: Path) -> None:
    temp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"downloading: {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Pryva/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
        total = int(response.headers.get("Content-Length") or "0")
        downloaded = 0
        while True:
            chunk = response.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total:
                percent = downloaded * 100 / total
                sys.stdout.write(f"\r  {percent:5.1f}%")
                sys.stdout.flush()
    if total:
        sys.stdout.write("\n")
    if temp.stat().st_size < MIN_BYTES[dest.name]:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded model is too small: {dest.name}")
    shutil.move(str(temp), str(dest))
    dest.chmod(0o600)
    print(f"saved: {dest}")
