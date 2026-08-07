# Contributing

Thanks for improving Pryva. Keep changes focused and privacy-preserving.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Guidelines

- Do not commit local camera captures, enrolled face profiles, model files, or
  generated data.
- Keep all image and face processing local by default.
- Add tests for changes that affect configuration, registry matching, model
  loading, or runtime state decisions.
- Document new user-facing commands in `README.md`.

## Reporting Issues

Include the Python version, operating system, OpenCV version, command used, and
the full error message. Do not attach private camera frames or biometric data.
