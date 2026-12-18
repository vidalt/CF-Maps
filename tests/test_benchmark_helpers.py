from __future__ import annotations

import time

import numpy as np

from experiments.helpers import (
    ba_resource_tag,
    choose_target_label,
    experiment_config_from_number,
    experiment_number_from_config,
    project_counterfactual,
    run_with_timeout,
    select_best_projected_candidate,
)


class _ThresholdModel:
    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return (X[:, 0] >= 0.5).astype(np.int64)


def _l1_cost(
    x_orig: np.ndarray,
    x_cf: np.ndarray,
    onehot_groups: list[list[int]] | None,
) -> float:
    del onehot_groups
    return float(np.sum(np.abs(x_orig - x_cf)))


def test_choose_target_label_excludes_current_label() -> None:
    target = choose_target_label([0, 1, 2], current_label=1, seed=7)
    assert target in {0, 2}


def test_experiment_number_maps_to_config_and_resource_tag() -> None:
    spec = experiment_config_from_number(151, one_based=True)
    assert spec.dataset_name == "Breast-Cancer-Wisconsin"
    assert spec.n_estimators == 5
    assert spec.max_depth == 2
    assert spec.seed == 2
    assert spec.resource_tag == "E5_D2_S2"
    assert ba_resource_tag(100, 7, 5) == "E100_D7_S5"
    assert (
        experiment_number_from_config(
            spec.dataset_name,
            spec.n_estimators,
            spec.max_depth,
            spec.seed,
            one_based=True,
        )
        == 151
    )


def test_project_counterfactual_snaps_discrete_and_onehot_values() -> None:
    x_orig = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_cf = np.array([0.49, 0.6, 0.4], dtype=np.float64)
    projected = project_counterfactual(
        x_orig=x_orig,
        x_cf=x_cf,
        feature_types=["D", "B", "B"],
        feature_possible_values=[[0.0, 1.0], [], []],
        bounds=(
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
        ),
        onehot_groups=[[1, 2]],
    )
    np.testing.assert_allclose(projected, np.array([0.0, 1.0, 0.0]))


def test_select_best_projected_candidate_prefers_valid_candidate() -> None:
    model = _ThresholdModel()
    query = np.array([0.1], dtype=np.float64)
    candidates = [
        np.array([0.2], dtype=np.float64),
        np.array([0.8], dtype=np.float64),
    ]
    best_candidate, best_cost, best_valid = select_best_projected_candidate(
        query=query,
        candidates=candidates,
        target_label=1,
        rf=model,  # type: ignore[arg-type]
        feature_types=["F"],
        feature_possible_values=[[]],
        onehot_groups=[],
        bounds=(
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        ),
        cost_fn=_l1_cost,
    )
    assert best_valid is True
    assert best_candidate is not None
    np.testing.assert_allclose(best_candidate, np.array([0.8]))
    assert np.isclose(best_cost, 0.7)


def test_run_with_timeout_returns_timeout_metadata() -> None:
    result = run_with_timeout(lambda: time.sleep(0.2), timeout_seconds=0.05)
    assert result.completed is False
    assert result.timed_out is True
    assert result.error is not None
    assert result.elapsed == 0.05


def test_missing_split_exports_reuse_preprocessing_seed(tmp_path, monkeypatch):
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from experiments import helpers

    monkeypatch.setattr(helpers, "BA_DATASETS_DIR", tmp_path)
    for dataset in ("Seeds", "COMPAS-ProPublica"):
        directory = tmp_path / dataset
        directory.mkdir()
        suffix = "fixed.full" if dataset == "COMPAS-ProPublica" else "full"
        frame = pd.DataFrame(
            {
                "x": np.arange(30) / 7,
                "b": np.arange(30) % 2,
                "target": np.arange(30) % 3,
            }
        )
        frame.to_csv(directory / f"{dataset}.{suffix}.csv", index=False)
        (directory / f"{dataset}.featurelist.csv").write_text("F,B,B\n")
        for seed in (1, 5):
            expected = train_test_split(
                frame.iloc[:, :-1].to_numpy(dtype=float),
                frame.target.to_numpy(dtype=np.int64),
                test_size=0.2,
                random_state=seed,
            )
            actual = helpers.load_dataset(
                dataset, n_estimators=5, max_depth=5, seed=seed
            )
            for observed, original in zip(
                actual, (expected[0], expected[2], expected[1], expected[3])
            ):
                np.testing.assert_allclose(observed, original, rtol=0, atol=1e-15)
        assert not list(directory.glob("*.train*.csv"))


def test_existing_split_exports_are_preserved(tmp_path, monkeypatch):
    import pandas as pd

    from experiments import helpers

    monkeypatch.setattr(helpers, "BA_DATASETS_DIR", tmp_path)
    directory = tmp_path / "Seeds"
    directory.mkdir()
    for kind, value in (("train", 7), ("test", 8)):
        pd.DataFrame({"x": [value], "target": [1]}).to_csv(
            directory / f"Seeds.{kind}E5_D5_S1.csv", index=False
        )
    X_train, y_train, X_test, y_test = helpers.load_dataset(
        "Seeds", n_estimators=5, max_depth=5, seed=1
    )
    np.testing.assert_array_equal(X_train, [[7]])
    np.testing.assert_array_equal(X_test, [[8]])
    np.testing.assert_array_equal(y_train, [1])
    np.testing.assert_array_equal(y_test, [1])


def test_mapper_uses_last_typed_column_as_outcome(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from experiments.helpers import load_dataset_and_mapper

    feature_module = ModuleType("ocean.feature")
    seen = {}

    def parse_features(frame, **kwargs):
        seen.update(kwargs)
        return frame, "mapper"

    feature_module.parse_features = parse_features
    monkeypatch.setitem(sys.modules, "ocean", ModuleType("ocean"))
    monkeypatch.setitem(sys.modules, "ocean.feature", feature_module)
    path = tmp_path / "Seeds.csv"
    path.with_suffix(".full.csv").write_text("feature,Class\n1,0\n2,1\n")
    path.with_suffix(".featurelist.csv").write_text("D,D\n")
    X, y, mapper = load_dataset_and_mapper(str(path), "Seeds")
    np.testing.assert_array_equal(X, [[1], [2]])
    np.testing.assert_array_equal(y, [0, 1])
    assert mapper == "mapper"
    assert seen["discretes"] == ("feature",)


def test_ocean_sidecar_preserves_first_data_row(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from experiments.helpers import load_dataset_and_mapper

    feature_module = ModuleType("ocean.feature")
    seen = {}

    def parse_features(frame, **kwargs):
        seen.update(kwargs)
        return frame, "mapper"

    feature_module.parse_features = parse_features
    monkeypatch.setitem(sys.modules, "ocean", ModuleType("ocean"))
    monkeypatch.setitem(sys.modules, "ocean.feature", feature_module)
    (tmp_path / "FICO.full.ocean.csv").write_text("category,Class\n0,0\n1,1\n")
    (tmp_path / "FICO.featurelist.ocean.csv").write_text("E,B\n")
    X, y, _ = load_dataset_and_mapper(str(tmp_path / "FICO.csv"), "FICO")
    np.testing.assert_array_equal(X, [[0], [1]])
    np.testing.assert_array_equal(y, [0, 1])
    assert seen["encoded"] == ("category",)


def test_benchmark_preserves_training_query_sampling_and_resume(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from experiments import Benchmarks as benchmark
    from experiments.helpers import ExperimentSpec

    train = np.array([[0.1], [0.2]])
    test = np.array([[0.8], [0.9]])
    context = SimpleNamespace(
        X_train=train, y_train=np.zeros(2), X_test=test, y_test=np.ones(2)
    )
    model = _ThresholdModel()
    model.classes_ = np.array([0, 1])
    model.score = lambda *args: 1.0
    monkeypatch.setattr(
        benchmark, "build_dataset_context", lambda *args, **kwargs: context
    )
    monkeypatch.setattr(benchmark, "train_rf", lambda *args, **kwargs: model)
    monkeypatch.setattr(benchmark, "check_rf", lambda *args: None)
    monkeypatch.setattr(benchmark, "N_SAMPLES", 2)
    path = tmp_path / "results.json"
    spec = ExperimentSpec("Seeds", 5, 2, 1)
    config = benchmark.BenchmarkConfig(learner="kdtree", methods=())
    benchmark.run_seed(spec, config, json_path=path)
    result = json.loads(path.read_text())
    assert result[0]["x_source"] == "X_test"
    assert sorted(row["query"][0] for row in result[1:]) == [0.8, 0.9]
    config = benchmark.BenchmarkConfig(learner="kdtree", methods=(), legacy_queries=True)
    benchmark.run_seed(spec, config, json_path=path)
    result = json.loads(path.read_text())
    assert result[0]["x_source"] == "X_train"
    assert sorted(row["query"][0] for row in result[1:]) == [0.1, 0.2]

    # Simulate an older interrupted run, including a not-yet-completed query row.
    original_query = benchmark.get_samples(train, 2, spec.seed)[0].tolist()
    path.write_text(json.dumps([{}, {"query": original_query}, {}]))
    sources = []
    original_sampler = benchmark.get_samples

    def sample(data, **kwargs):
        sources.append(data)
        return original_sampler(data, **kwargs)

    monkeypatch.setattr(benchmark, "get_samples", sample)
    benchmark.run_seed(spec, config, resume=True, json_path=path)
    resumed = json.loads(path.read_text())
    np.testing.assert_array_equal(sources[0], train)
    assert resumed[1]["query"] == original_query
