import numpy as np

from pryva.registry import FaceRegistry, normalize_feature


def test_normalize_feature_has_unit_norm() -> None:
    vector = normalize_feature(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(vector, np.array([0.6, 0.8], dtype=np.float32))


def test_registry_matches_best_profile(tmp_path) -> None:
    registry = FaceRegistry(tmp_path)
    registry.add_profile("Alice", [np.array([1.0, 0.0], dtype=np.float32)])
    registry.add_profile("Bob", [np.array([0.0, 1.0], dtype=np.float32)])

    match = registry.match(np.array([0.9, 0.1], dtype=np.float32), threshold=0.8)

    assert match.accepted
    assert match.name == "Alice"
    assert match.score > 0.9

