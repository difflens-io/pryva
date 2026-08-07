# Pryva

Pryva is a local anti-peek camera guard for personal desktops. It watches a
user-selected camera region, treats enrolled faces as authorized, and raises a
local alert when an unknown face or a person-like shape appears in the protected
area.

Pryva is an MVP for personal awareness, not an unattended security system.

## Privacy Principles

- Video frames are processed locally.
- Stranger photos, videos, and face images are not saved by default.
- Only face embeddings that you explicitly enroll are stored.
- Pryva does not bypass macOS camera permissions, camera indicators, or system
  privacy prompts.

## Requirements

- Python 3.10 or newer.
- A local webcam or a video file for testing.
- macOS for the default notification command. The core Python package also runs
  on other platforms when OpenCV can access the video source.

## Quick Start

```bash
git clone https://github.com/difflens-io/pryva.git
cd pryva
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m pryva download-models
python -m pryva init
python -m pryva select-roi
python -m pryva enroll --name me
python -m pryva run
```

When Pryva opens the camera for the first time, macOS may ask you to grant
camera access to Terminal, iTerm, or your IDE.

## Commands

```bash
python -m pryva download-models
python -m pryva init
python -m pryva show-config
python -m pryva select-roi --camera-index 0
python -m pryva enroll --name me --samples 20
python -m pryva profiles
python -m pryva run
```

You can use a video file instead of a camera while testing:

```bash
python -m pryva run --source /path/to/test.mp4
```

## Data Directory

Pryva stores local configuration, models, and enrolled profile embeddings in:

```text
~/.pryva
```

Override the location with `PRYVA_HOME`:

```bash
export PRYVA_HOME=/path/to/pryva-data
```

Expected layout:

```text
~/.pryva/
  config.json
  models/
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
  profiles/
    me.npz
```

## How It Works

1. Read frames from a camera or video source.
2. Mirror camera preview frames by default for front-facing webcam use.
3. Crop the configured region of interest.
4. Detect faces with OpenCV YuNet.
5. Extract face embeddings with OpenCV SFace.
6. Compare detected faces with the local authorized face registry.
7. Alert after repeated unknown-face detections.
8. Fall back to OpenCV HOG person detection when no face is visible.

## Limitations

- Face recognition thresholds need local tuning for lighting, angle, and camera
  quality.
- The HOG person detector is a lightweight fallback and can produce false
  positives.
- Enrolled face embeddings are not encrypted yet. Store the Pryva data directory
  on a trusted personal machine.
- Pryva should not be used as the only control for physical or information
  security.

## Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

Pryva is released under the MIT License. See [LICENSE](LICENSE).
