from types import SimpleNamespace

import numpy as np
import pytest

from experiments import cfmap


def test_rectangle_validation_respects_categorical_domain():
    points = np.array([[1.0, 0.0], [0.0, 1.0]])

    class Model:
        def predict(self, samples):
            assert np.all((samples == 0) | (samples == 1))
            assert np.all(samples.sum(axis=1) == 1)
            return np.zeros(len(samples))

    rectangle = SimpleNamespace(lb=np.zeros(2), ub=np.ones(2), class_label=0)
    assert cfmap.validate_rectangle(rectangle, Model(), points)
    rectangle.class_label = 1
    assert not cfmap.validate_rectangle(rectangle, Model(), points)


def test_multinorm_requires_preprocessed_forest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cfmap, "get_rf_model_path", lambda *args: tmp_path / "missing.pkl"
    )
    with pytest.raises(FileNotFoundError, match="BAExperiments"):
        cfmap.run_seed_multinorm("Seeds", 5, 2, 1, "kdtree", tmp_path)
