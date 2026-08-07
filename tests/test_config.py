from pryva.config import AppConfig, ROI


def test_config_round_trip_keeps_roi() -> None:
    config = AppConfig(roi=ROI(x=10, y=20, width=300, height=200))
    restored = AppConfig.from_dict(config.to_dict())
    assert restored.roi == config.roi
    assert restored.camera_index == 0


def test_active_roi_defaults_to_full_frame() -> None:
    config = AppConfig()
    assert config.active_roi(640, 480) == ROI(0, 0, 640, 480)


def test_active_roi_clamps_to_frame() -> None:
    config = AppConfig(roi=ROI(x=10, y=20, width=1000, height=1000))
    assert config.active_roi(640, 480) == ROI(10, 20, 630, 460)

