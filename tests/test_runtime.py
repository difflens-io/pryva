from pryva.runtime import parse_source


def test_parse_source_defaults_to_camera_index() -> None:
    assert parse_source(None, 2) == 2


def test_parse_source_accepts_numeric_camera_string() -> None:
    assert parse_source("1", 0) == 1


def test_parse_source_keeps_video_path() -> None:
    assert parse_source("/tmp/sample.mp4", 0) == "/tmp/sample.mp4"
