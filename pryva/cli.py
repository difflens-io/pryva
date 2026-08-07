from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import AppConfig, default_data_dir, ensure_data_dirs, load_config, save_config
from .model_store import download_models, ensure_models
from .registry import FaceRegistry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pryva", description="Local anti-peek camera guard.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(), help="Pryva data directory.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Create Pryva data directories and default config.")
    init_parser.add_argument("--download-models", action="store_true", help="Download YuNet and SFace models.")

    download_parser = subparsers.add_parser("download-models", help="Download local model files.")
    download_parser.add_argument("--force", action="store_true", help="Re-download even if model files exist.")

    subparsers.add_parser("show-config", help="Print effective config.")
    subparsers.add_parser("profiles", help="List enrolled authorized profiles.")

    roi_parser = subparsers.add_parser("select-roi", help="Select protected camera region.")
    roi_parser.add_argument("--camera-index", type=int, default=None)
    roi_parser.add_argument("--source", type=str, default=None, help="Camera index or video path.")

    enroll_parser = subparsers.add_parser("enroll", help="Enroll an authorized face.")
    enroll_parser.add_argument("--name", required=True, help="Profile name.")
    enroll_parser.add_argument("--samples", type=int, default=20, help="Number of face samples to collect.")
    enroll_parser.add_argument("--camera-index", type=int, default=None)
    enroll_parser.add_argument("--source", type=str, default=None, help="Camera index or video path.")

    run_parser = subparsers.add_parser("run", help="Run Pryva guard.")
    run_parser.add_argument("--camera-index", type=int, default=None)
    run_parser.add_argument("--source", type=str, default=None, help="Camera index or video path.")
    run_parser.add_argument("--no-preview", action="store_true", help="Run without OpenCV preview window.")

    args = parser.parse_args(argv)
    data_dir = args.data_dir.expanduser()

    if args.command == "init":
        ensure_data_dirs(data_dir)
        config_path = save_config(AppConfig(), data_dir)
        print(f"config saved: {config_path}")
        if args.download_models:
            download_models(data_dir)
        return

    if args.command == "download-models":
        ensure_data_dirs(data_dir)
        download_models(data_dir, force=args.force)
        return

    if args.command == "show-config":
        config = load_config(data_dir)
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return

    if args.command == "profiles":
        profiles = FaceRegistry(data_dir).list_profiles()
        if not profiles:
            print("No profiles enrolled.")
            return
        for profile in profiles:
            print(f"{profile.name}\t{len(profile.embeddings)} samples\t{profile.path}")
        return

    if args.command == "select-roi":
        ensure_models(data_dir)
        from .runtime import select_roi

        path = select_roi(data_dir, camera_index=args.camera_index, source=args.source)
        print(f"config saved: {path}")
        return

    if args.command == "enroll":
        if args.samples <= 0:
            raise SystemExit("--samples must be greater than 0")
        from .runtime import enroll_face

        path = enroll_face(
            data_dir,
            name=args.name,
            samples=args.samples,
            camera_index=args.camera_index,
            source=args.source,
        )
        print(f"enrolled: {path}")
        return

    if args.command == "run":
        from .runtime import run_guard

        run_guard(
            data_dir,
            camera_index=args.camera_index,
            source=args.source,
            preview=not args.no_preview,
        )
        return

    raise SystemExit(f"unknown command: {args.command}")
