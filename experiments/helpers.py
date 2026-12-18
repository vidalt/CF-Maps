from __future__ import annotations

import json
import math
import re
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generic, Literal, Optional, TypeVar, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split  # type: ignore

from cfmaps import CFMapsGenerator

# --- CFMaps only ---
from cfmaps.utils._BAWrapper import (
    BANode,
    BornAgainTree,
    get_hyper_rectangles_from_ba_tree as get_hyper_rectangles_from_ba_tree,
)
from experiments.parameters import (
    BA_DATASETS_DIR,
    BA_FORESTS_DIR,
    DATASETS,
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    EXPERIMENT_FORESTS_DIR,
    MAX_DEPTHS,
    N_ESTIMATORS,
    SEEDS,
    TEST_SIZE,
    TOTAL_BASE_EXPERIMENTS,
    TOTAL_EXPERIMENTS,
    encoded_features,
)

T = TypeVar("T")
PERFORMANCE_FILE_RE = re.compile(
    r"^performances_(?P<dataset>.+)_estimators(?P<n_estimators>\d+)_depth(?P<max_depth>\d+)_seed(?P<seed>\d+)\.json$"
)


@dataclass(frozen=True)
class ExperimentSpec:
    dataset_name: str
    n_estimators: int
    max_depth: int
    seed: int

    @property
    def resource_tag(self) -> str:
        return ba_resource_tag(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            seed=self.seed,
        )


@dataclass(frozen=True)
class BenchmarkResultRun:
    dataset: str
    n_estimators: int
    max_depth: int
    seed: int
    global_metrics: dict[str, Any]
    points: list[dict[str, Any]]
    path: Path


def generate_samples_in_rectangle(
    n_samples: int,
    lb: np.ndarray[Any, np.dtype[np.float64]],
    ub: np.ndarray[Any, np.dtype[np.float64]],
    X_train: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Sample observed feasible points; this is a spot check, not certification."""
    generator = np.random.default_rng(seed=42)
    shuffled_train = X_train.copy()
    generator.shuffle(shuffled_train)
    inside = np.all((shuffled_train >= lb) & (shuffled_train <= ub), axis=1)
    return shuffled_train[inside][:n_samples]


def ba_resource_tag(n_estimators: int, max_depth: int, seed: int) -> str:
    return f"E{n_estimators}_D{max_depth}_S{seed}"


def experiment_config_from_number(
    experiment_number: int,
    seed: int | None = None,
    *,
    one_based: bool = True,
) -> ExperimentSpec:
    """
    Map an experiment number to the canonical dataset/RF/depth/seed configuration.

    If seed is provided, experiment_number indexes only dataset/RF/depth and the
    explicit seed is attached. If seed is omitted, experiment_number indexes the
    full dataset/RF/depth/seed grid.
    """
    index = experiment_number - 1 if one_based else experiment_number
    upper_bound = TOTAL_BASE_EXPERIMENTS if seed is not None else TOTAL_EXPERIMENTS
    if index < 0 or index >= upper_bound:
        start = 1 if one_based else 0
        end = upper_bound if one_based else upper_bound - 1
        raise ValueError(f"experiment_number must be in [{start}, {end}].")

    seed_index = 0
    base_index = index
    if seed is None:
        seed_index, base_index = divmod(index, TOTAL_BASE_EXPERIMENTS)
        selected_seed = SEEDS[seed_index]
    else:
        if seed not in SEEDS:
            raise ValueError(f"seed must be one of: {', '.join(map(str, SEEDS))}.")
        selected_seed = seed

    dataset_index = base_index % len(DATASETS)
    estimator_index = (base_index // len(DATASETS)) % len(N_ESTIMATORS)
    depth_index = (base_index // (len(DATASETS) * len(N_ESTIMATORS))) % len(MAX_DEPTHS)
    return ExperimentSpec(
        dataset_name=DATASETS[dataset_index],
        n_estimators=N_ESTIMATORS[estimator_index],
        max_depth=MAX_DEPTHS[depth_index],
        seed=selected_seed,
    )


def experiment_number_from_config(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
    *,
    one_based: bool = True,
) -> int:
    base_index = (
        DATASETS.index(dataset_name)
        + N_ESTIMATORS.index(n_estimators) * len(DATASETS)
        + MAX_DEPTHS.index(max_depth) * len(N_ESTIMATORS) * len(DATASETS)
    )
    index = SEEDS.index(seed) * TOTAL_BASE_EXPERIMENTS + base_index
    return index + 1 if one_based else index


def get_rf_model_path(
    dataset_name: str, n_estimators: int, max_depth: int, seed: int
) -> Path:
    return (
        EXPERIMENT_FORESTS_DIR
        / f"RF_{dataset_name}_{n_estimators}_{max_depth}_{seed}.joblib"
    )


def get_ba_tree_path(
    dataset_name: str, n_estimators: int, max_depth: int, seed: int
) -> Path:
    tag = ba_resource_tag(n_estimators=n_estimators, max_depth=max_depth, seed=seed)
    return BA_FORESTS_DIR / dataset_name / f"{dataset_name}.{tag}.tree"


def finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    return parsed if math.isfinite(parsed) else None


def mean_std(values: list[float], *, ddof: int = 1) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    std = 0.0 if arr.size <= ddof else float(np.std(arr, ddof=ddof))
    return float(np.mean(arr)), std


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_performance_filename(name: str) -> tuple[str, int, int, int] | None:
    match = PERFORMANCE_FILE_RE.match(name)
    if match is None:
        return None
    return (
        match.group("dataset"),
        int(match.group("n_estimators")),
        int(match.group("max_depth")),
        int(match.group("seed")),
    )


def experiment_result_filename(
    dataset: str, n_estimators: int, max_depth: int, seed: int
) -> str:
    return f"experiment_{dataset}_estimators{n_estimators}_depth{max_depth}_seed{seed}.json"


def load_benchmark_result_run(path: str | Path) -> BenchmarkResultRun:
    perf_path = Path(path)
    parsed = parse_performance_filename(perf_path.name)
    if parsed is None:
        raise ValueError(f"Unexpected performances filename: {perf_path.name}")
    payload = read_json(perf_path)
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise ValueError(f"Unexpected performances JSON structure: {perf_path}")
    dataset, n_estimators, max_depth, seed = parsed
    points = [entry if isinstance(entry, dict) else {} for entry in payload[1:]]
    return BenchmarkResultRun(
        dataset=dataset,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
        global_metrics=dict(payload[0]),
        points=points,
        path=perf_path,
    )


def load_benchmark_result_runs(
    results_root: str | Path, *, paper_slices: bool = False
) -> Iterator[BenchmarkResultRun]:
    """Read one run at a time, optionally selecting the two paper sweeps."""
    for path in sorted(Path(results_root).rglob("performances_*.json")):
        config = parse_performance_filename(path.name)
        if config is None:
            continue
        _, trees, depth, _ = config
        if paper_slices and trees != DEFAULT_N_ESTIMATORS and depth != DEFAULT_MAX_DEPTH:
            continue
        yield load_benchmark_result_run(path)


class MethodTimeoutError(TimeoutError):
    """Raised when a benchmark step exceeds its configured wall-clock limit."""


@dataclass(frozen=True)
class TimedCallResult(Generic[T]):
    completed: bool
    value: T | None
    elapsed: float
    error: str | None
    timed_out: bool


@contextmanager
def time_limit(timeout_seconds: float | None):
    if timeout_seconds is None or timeout_seconds <= 0:
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    start = time.perf_counter()

    def _handle_timeout(_signum: int, _frame: Any) -> None:
        raise MethodTimeoutError(f"Timed out after {timeout_seconds:.0f}s")

    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0.0 or previous_timer[1] > 0.0:
            elapsed = time.perf_counter() - start
            remaining = max(previous_timer[0] - elapsed, 0.0)
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def run_with_timeout(
    func: Callable[[], T],
    timeout_seconds: float | None,
) -> TimedCallResult[T]:
    start = time.perf_counter()
    try:
        with time_limit(timeout_seconds):
            value = func()
    except MethodTimeoutError as exc:
        elapsed = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else time.perf_counter() - start
        )
        return TimedCallResult(
            completed=False,
            value=None,
            elapsed=elapsed,
            error=str(exc),
            timed_out=True,
        )
    except Exception as exc:  # pragma: no cover - exercised through callers
        return TimedCallResult(
            completed=False,
            value=None,
            elapsed=time.perf_counter() - start,
            error=f"{type(exc).__name__}: {exc}",
            timed_out=False,
        )
    return TimedCallResult(
        completed=True,
        value=value,
        elapsed=time.perf_counter() - start,
        error=None,
        timed_out=False,
    )


def parse_onehot_groups(encoded_features_str: str | None) -> list[list[int]]:
    if not encoded_features_str:
        return []
    groups: list[list[int]] = []
    for group_str in encoded_features_str.split(";"):
        group_str = group_str.strip()
        if not group_str:
            continue
        groups.append(
            [int(token.strip()) for token in group_str.split(",") if token.strip()]
        )
    return groups


def _count_feasible_typed_cells(
    split_levels: Dict[int, list[float]],
    n_features: int,
    feature_types: list[str] | None = None,
    encoded_features_str: str | None = None,
) -> int:
    types = [str(t).upper() for t in (feature_types or ["F"] * n_features)]
    onehot_groups = parse_onehot_groups(encoded_features_str)
    grouped_features = {feature for group in onehot_groups for feature in group}
    used_features = set(split_levels)
    count = 1

    for group in onehot_groups:
        used_in_group = sum(1 for feature in group if feature in used_features)
        group_states = used_in_group + (1 if used_in_group < len(group) else 0)
        count *= max(group_states, 1)

    for feature in range(n_features):
        if feature in grouped_features:
            continue
        if types[feature] == "B":
            count *= 2 if feature in used_features else 1
        else:
            count *= len(split_levels.get(feature, [])) + 1

    return count


def _validate_rounded_split_levels(
    split_levels: Dict[int, list[float]],
    n_features: int,
    feature_types: list[str] | None = None,
    encoded_features_str: str | None = None,
    n_bins: int = 10,
) -> None:
    """Validate the number of effective rounded thresholds feature by feature."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    types = [str(t).upper() for t in (feature_types or ["F"] * n_features)]
    if len(types) != n_features:
        raise ValueError(f"Expected {n_features} feature types, received {len(types)}.")
    encoded = {
        feature
        for group in parse_onehot_groups(encoded_features_str)
        for feature in group
    }
    for feature, levels in sorted(split_levels.items()):
        if feature < 0 or feature >= n_features:
            raise AssertionError(
                f"RF contains an invalid split feature {feature}; "
                f"expected an index in [0, {n_features - 1}]."
            )
        is_binary = types[feature] == "B" or feature in encoded
        max_thresholds = 1 if is_binary else n_bins - 1
        if len(levels) > max_thresholds:
            feature_kind = "binary/one-hot" if is_binary else f"{n_bins}-bin"
            raise AssertionError(
                "Too many distinct thresholds after rounding for "
                f"feature {feature} ({feature_kind}): found {len(levels)}, "
                f"maximum {max_thresholds}. Thresholds: {levels}"
            )


def round_rf_thresholds(
    rf: RandomForestClassifier,
    feature_types: list[str] | None = None,
    encoded_features_str: str | None = None,
) -> RandomForestClassifier:
    """
    Round the random forest trees thresholds.
    Args :
        rf : the random forest classifier
    """
    split_levels = get_split_levels(rf)
    n_cells_before = math.prod(len(levels) + 1 for levels in split_levels.values())
    n_features = int(getattr(rf, "n_features_in_", len(split_levels)))
    feasible_cells_before = _count_feasible_typed_cells(
        split_levels,
        n_features=n_features,
        feature_types=feature_types,
        encoded_features_str=encoded_features_str,
    )
    for clf in rf.estimators_:  # type: ignore
        for i, t in enumerate(clf.tree_.threshold):  # type: ignore
            clf.tree_.threshold[i] = np.float32(round(t))  # type: ignore
    split_levels = get_split_levels(rf)
    n_cells = math.prod(len(levels) + 1 for levels in split_levels.values())
    feasible_cells_after = _count_feasible_typed_cells(
        split_levels,
        n_features=n_features,
        feature_types=feature_types,
        encoded_features_str=encoded_features_str,
    )
    _validate_rounded_split_levels(
        split_levels,
        n_features=n_features,
        feature_types=feature_types,
        encoded_features_str=encoded_features_str,
        n_bins=10,
    )
    if feature_types is None and encoded_features_str is None:
        print(f"Number of cells before/after rounding: {n_cells_before}/{n_cells}")
    else:
        print(
            f"Number of cells before/after rounding (grid): {n_cells_before}/{n_cells}"
        )
        print(
            "Number of one-hot/type-feasible cells before/after rounding: "
            f"{feasible_cells_before}/{feasible_cells_after}"
        )
    return rf


def get_split_levels(rf: RandomForestClassifier) -> Dict[int, list[float]]:
    # Get the set of the different thresholds used for splitting in the random forest
    # By dimension
    split_levels = {}
    for tree in rf.estimators_:
        for node in tree.tree_.__getstate__()["nodes"]:  # type: ignore
            feature = node["feature"]  # type: ignore
            if feature < 0:
                continue
            threshold = node["threshold"]  # type: ignore
            if feature not in split_levels:
                split_levels[feature] = set()
            split_levels[feature].add(threshold)
    # Convert the sets to sorted lists
    for feature in split_levels:  # type: ignore
        split_levels[feature] = sorted(list(split_levels[feature]))  # type: ignore
    return split_levels  # type: ignore


def parse_ba_tree_file(path: Union[str, Path]) -> BornAgainTree:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    print("Parsing BA-tree file:", path)
    nodes: Dict[int, BANode] = {}
    n_features_guess: Optional[int] = None
    n_classes_guess: Optional[int] = None

    m_feat = re.search(r"NB_FEATURES:\s*(\d+)", text)
    if m_feat:
        n_features_guess = int(m_feat.group(1))
    m_cls = re.search(r"NB_CLASSES:\s*(\d+)", text)
    if m_cls:
        n_classes_guess = int(m_cls.group(1))

    line_re = re.compile(
        r"^\s*(\d+)\s+(LN|IN)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+"
        r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+(\d+)\s+(-?\d+)"
        r"(?:\s+([01]))?\s*$"
    )

    for raw_line in text.splitlines():
        m = line_re.match(raw_line)
        if not m:
            continue
        node_id = int(m.group(1))
        kind = m.group(2)
        left = int(m.group(3))
        right = int(m.group(4))
        feat = int(m.group(5))
        thr = float(m.group(6))
        depth = int(m.group(7))
        pred = int(m.group(8))
        certified = True if m.group(9) is None else bool(int(m.group(9)))

        nodes[node_id] = BANode(
            node_id=node_id,
            kind=kind,
            left=left,
            right=right,
            feature=feat,
            threshold=thr,
            depth=depth,
            pred_class=pred,
            certified=certified,
        )

    if not nodes:
        raise ValueError("Could not parse any nodes from BA-tree output.")

    internal_feats = [
        n.feature for n in nodes.values() if n.kind == "IN" and n.feature >= 0
    ]
    if n_features_guess is None:
        n_features_guess = (max(internal_feats) + 1) if internal_feats else 0

    leaf_preds = [
        n.pred_class for n in nodes.values() if n.kind == "LN" and n.pred_class >= 0
    ]
    if n_classes_guess is None:
        n_classes_guess = (max(leaf_preds) + 1) if leaf_preds else 2

    return BornAgainTree(
        nodes=nodes, n_features=n_features_guess, n_classes=n_classes_guess, root_id=0
    )


def load_dataset(
    name: str,
    exp_idx: int | str | None = None,
    *,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    seed: int | None = None,
    resource_tag: str | None = None,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.int64]],
]:
    if resource_tag is None:
        if n_estimators is not None and max_depth is not None and seed is not None:
            resource_tag = ba_resource_tag(
                n_estimators=n_estimators,
                max_depth=max_depth,
                seed=seed,
            )
        elif exp_idx is not None:
            resource_tag = str(exp_idx)
        else:
            raise ValueError(
                "load_dataset needs resource_tag, n_estimators/max_depth/seed, or a legacy exp_idx."
            )

    dataset_prefix = BA_DATASETS_DIR / name / name
    train_path = Path(f"{dataset_prefix}.train{resource_tag}.csv")
    test_path = Path(f"{dataset_prefix}.test{resource_tag}.csv")
    if seed is not None and (not train_path.exists() or not test_path.exists()):
        # BAExperiments creates these exports from this same seeded source split.
        # Reconstruct in memory when the exports were not transferred.
        print(f"Reconstructing {name} train/test split with preprocessing seed={seed}")
        (X_train, X_test, y_train, y_test), _, _ = load_source_dataset_split(name, seed)
        return X_train, y_train, X_test, y_test
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    X_train = train_data.drop(columns=["target"]).to_numpy(dtype=np.float64)
    y_train = train_data["target"].to_numpy(dtype=np.int64)
    X_test = test_data.drop(columns=["target"]).to_numpy(dtype=np.float64)
    y_test = test_data["target"].to_numpy(dtype=np.int64)
    return X_train, y_train, X_test, y_test


def load_source_dataset_split(
    dataset_name: str,
    seed: int,
) -> tuple[
    tuple[
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.int64]],
        np.ndarray[Any, np.dtype[np.int64]],
    ],
    list[str],
    list[str],
]:
    dataset_dir = BA_DATASETS_DIR / dataset_name
    if dataset_name in encoded_features:
        dataset_path = dataset_dir / f"{dataset_name}.fixed.full.csv"
    else:
        dataset_path = dataset_dir / f"{dataset_name}.full.csv"
    feature_types_path = dataset_dir / f"{dataset_name}.featurelist.csv"

    df = pd.read_csv(dataset_path)
    columns_names = df.columns.to_list()[:-1]
    feature_types = pd.read_csv(feature_types_path, header=None).iloc[0].tolist()[:-1]
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy(dtype=np.float64).astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(  # type: ignore
        X, y, test_size=TEST_SIZE, random_state=seed
    )
    return (X_train, X_test, y_train, y_test), feature_types, columns_names  # type: ignore


def load_dataset_and_mapper(
    dataset_path: str,
    dataset_name: str,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.int64]], Any
]:
    try:
        from ocean.feature import parse_features
    except ImportError as exc:
        raise RuntimeError(
            "OCEAN is required to load the dataset mapper used by the MIP benchmark."
        ) from exc

    # The mapper must see the same processed feature domains as the forest.
    # For one-hot datasets OCEAN needs the original categorical columns.
    source = Path(dataset_path)
    suffix = ".ocean.csv" if dataset_name in encoded_features else ".csv"
    data = pd.read_csv(source.with_suffix(".full" + suffix))
    types = pd.Index(
        pd.read_csv(source.with_suffix(".featurelist" + suffix), header=None)
        .iloc[0]
        .tolist()
    )
    columns = data.columns
    # All bundled representations put the outcome last (usually named Class).
    target = columns[-1]
    y = data[target].astype(int)
    discretes = tuple(columns[(types == "D") & (columns != target)].to_list())
    encoded = tuple(columns[(types == "E") & (columns != target)].to_list())
    data = data.drop(columns=[target])

    data, mapper = parse_features(
        data,
        discretes=discretes,
        encoded=encoded,
        scale=False,
        drop_constant=False,
        drop_na=False,
    )
    X = data.to_numpy(dtype=np.float64)
    y = y.to_numpy(dtype=np.int64)
    return X, y, mapper  # type: ignore


def get_feature_data(
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    typed_csv_path: str | Path,
) -> tuple[list[Literal["F", "D", "E", "B"]], list[list[float]]]:
    feature_path = Path(typed_csv_path).with_suffix(".featurelist.csv")
    df_feature = pd.read_csv(feature_path, header=None)
    feature_types = df_feature.iloc[0].to_list()[:-1]

    fpv: list[list[float]] = []
    for i, t in enumerate(feature_types):
        if t in {"D", "E", "B"}:
            fpv.append(np.unique(X_train[:, i]).astype(float).tolist())  # type: ignore
        else:
            fpv.append([])
    return feature_types, fpv  # type: ignore


def get_feature_bounds_from_dataset(X: np.ndarray[Any, np.dtype[np.float64]]):
    return np.min(X, axis=0), np.max(X, axis=0)


def choose_target_label(
    classes: list[int] | np.ndarray[Any, np.dtype[np.int64]],
    current_label: int,
    seed: int,
) -> int:
    candidate_labels = [int(label) for label in classes if int(label) != current_label]
    if not candidate_labels:
        raise ValueError("A benchmark query needs at least two classes.")
    rng = np.random.default_rng(seed=seed)
    return int(rng.choice(candidate_labels))


def project_counterfactual(
    x_orig: np.ndarray[Any, np.dtype[np.float64]],
    x_cf: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[str],
    feature_possible_values: list[list[float]],
    bounds: tuple[
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ],
    onehot_groups: list[list[int]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    projected = np.array(x_cf, dtype=np.float64, copy=True)
    bound_min, bound_max = bounds
    projected = np.clip(projected, bound_min, bound_max)

    grouped_features = {idx for group in onehot_groups for idx in group}
    for idx, feature_type in enumerate(feature_types):
        if idx in grouped_features:
            continue

        values = feature_possible_values[idx]
        if values:
            values_arr = np.asarray(values, dtype=np.float64)
            nearest_index = int(np.argmin(np.abs(values_arr - projected[idx])))
            projected[idx] = float(values_arr[nearest_index])
        elif feature_type in {"D", "B"}:
            projected[idx] = float(round(projected[idx]))

    for group in onehot_groups:
        group_values = projected[group]
        if np.isclose(group_values.sum(), 1.0) and np.all(
            np.isin(group_values, [0.0, 1.0])
        ):
            continue

        group_orig = x_orig[group]
        best_local_idx = int(np.argmax(group_values))
        if np.allclose(group_values, group_values[best_local_idx]):
            best_local_idx = int(np.argmax(group_orig))
        projected[group] = 0.0
        projected[group[best_local_idx]] = 1.0

    return projected


def select_best_projected_candidate(
    query: np.ndarray[Any, np.dtype[np.float64]],
    candidates: list[np.ndarray[Any, np.dtype[np.float64]]],
    target_label: int,
    rf: RandomForestClassifier,
    feature_types: list[str],
    feature_possible_values: list[list[float]],
    onehot_groups: list[list[int]],
    bounds: tuple[
        np.ndarray[Any, np.dtype[np.float64]],
        np.ndarray[Any, np.dtype[np.float64]],
    ],
    cost_fn: Callable[
        [
            np.ndarray[Any, np.dtype[np.float64]],
            np.ndarray[Any, np.dtype[np.float64]],
            list[list[int]] | None,
        ],
        float,
    ],
) -> tuple[np.ndarray[Any, np.dtype[np.float64]] | None, float, bool]:
    best_candidate: np.ndarray[Any, np.dtype[np.float64]] | None = None
    best_cost = float("inf")
    best_valid = False

    for candidate in candidates:
        projected = project_counterfactual(
            x_orig=query,
            x_cf=candidate,
            feature_types=feature_types,
            feature_possible_values=feature_possible_values,
            bounds=bounds,
            onehot_groups=onehot_groups,
        )
        cost = cost_fn(query, projected, onehot_groups)
        valid = bool(int(rf.predict(projected.reshape(1, -1))[0]) == target_label)  # type: ignore[arg-type]
        if best_candidate is None:
            best_candidate = projected
            best_cost = cost
            best_valid = valid
            continue
        if valid and not best_valid:
            best_candidate = projected
            best_cost = cost
            best_valid = True
            continue
        if valid == best_valid and cost < best_cost:
            best_candidate = projected
            best_cost = cost
            best_valid = valid

    return best_candidate, best_cost, best_valid


def generate_samples(
    data: np.ndarray[Any, np.dtype[np.float64]],
    n_samples: int,
    random_state: int,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    rng = np.random.default_rng(seed=random_state)
    samples: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    n_features = data.shape[1]
    values = [np.unique(data[:, i]) for i in range(n_features)]
    for _ in range(n_samples):
        s = np.zeros(n_features, dtype=np.float64)
        for i in range(n_features):
            s[i] = float(rng.choice(values[i]))
        samples.append(s)  # type: ignore
    return np.array(samples, dtype=np.float64)


def get_samples(
    data: np.ndarray[Any, np.dtype[np.float64]],
    n_samples: int,
    random_state: int,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    rng = np.random.default_rng(seed=random_state)
    if len(data) >= n_samples:
        return rng.choice(data, size=n_samples, replace=False)
    remaining = n_samples - len(data)
    return np.vstack((data.copy(), generate_samples(data, remaining, random_state)))


def l1_cost(
    x: np.ndarray[Any, np.dtype[np.float64]],
    x_cf: np.ndarray[Any, np.dtype[np.float64]],
    onehot_groups: list[list[int]],
) -> float:
    cost = float(np.sum(np.abs(x - x_cf)))
    for group in onehot_groups:
        if int(np.argmax(x[group])) != int(np.argmax(x_cf[group])):
            cost -= 1.0
    return cost


def build_lire(
    rf: RandomForestClassifier,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[str],
    possible_values: list[list[float]],
    onehot_groups: list[list[int]],
) -> tuple[CFMapsGenerator | None, dict[str, Any]]:
    start = time.perf_counter()
    try:
        lire = CFMapsGenerator(
            rf,
            norm=1,
            feature_types=feature_types,
            backend="lire",
            feature_possible_values=possible_values,
            data=X_train,
            onehot_groups=onehot_groups,
        )
        lire.train_brute_force()
        return lire, {
            "lire_build_time": time.perf_counter() - start,
            "lire_build_error": None,
            "lire_n_regions": int(
                sum(len(regions) for regions in lire.rectangles.values())
            ),
        }
    except Exception as exc:
        return None, {
            "lire_build_time": time.perf_counter() - start,
            "lire_build_error": f"{type(exc).__name__}: {exc}",
            "lire_n_regions": None,
        }


def query_lire(
    lire: CFMapsGenerator,
    x: np.ndarray[Any, np.dtype[np.float64]],
    target_label: int,
    rf: RandomForestClassifier,
    onehot_groups: list[list[int]],
    timeout_seconds: int,
) -> dict[str, Any]:
    timed = run_with_timeout(
        lambda: lire.explain(x, desired_class=target_label),
        timeout_seconds=timeout_seconds,
    )
    if not timed.completed or timed.value is None:
        return {
            "lire_valid": False,
            "lire_cost": float("inf"),
            "lire_explain_time": timed.elapsed,
            "lire_cf": None,
            "lire_error": timed.error or "LiRE returned no counterfactual",
        }
    x_cf = np.asarray(timed.value, dtype=np.float64).reshape(-1)
    valid = int(rf.predict(x_cf.reshape(1, -1))[0]) == target_label
    return {
        "lire_valid": valid,
        "lire_cost": l1_cost(x, x_cf, onehot_groups),
        "lire_explain_time": timed.elapsed,
        "lire_cf": x_cf.tolist(),
        "lire_error": "" if valid else "RF target mismatch",
    }
