from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from cfmaps import CFMapsGenerator
from cfmaps.utils._BAWrapper import BornAgainTree
from cfmaps.utils._rectangles import HRectangle
from cfmaps.utils.featureTweakPy.featureTweakPy import feature_tweaking  # type: ignore
from experiments.eece_adapter import build_eece, query_eece
from experiments.helpers import (
    PERFORMANCE_FILE_RE,
    ExperimentSpec,
    choose_target_label,
    experiment_config_from_number,
    generate_samples_in_rectangle,
    get_ba_tree_path,
    get_feature_bounds_from_dataset,
    get_feature_data,
    get_hyper_rectangles_from_ba_tree,
    get_rf_model_path,
    get_samples,
    load_dataset,
    load_dataset_and_mapper,
    parse_ba_tree_file,
    parse_onehot_groups,
    round_rf_thresholds,
    run_with_timeout,
    select_best_projected_candidate,
)
from experiments.parameters import (
    BA_DATASETS_DIR,
    DICE_INITIALIZATION,
    DICE_MAXITERATIONS,
    DICE_METHOD,
    DICE_POSTHOC_SPARSITY,
    DICE_THRESH,
    DICE_TOTAL_CFS,
    IMPLICIT_VALID_METHODS,
    LOG_EVERY,
    METHOD_TIMEOUT_SECONDS,
    N_SAMPLES,
    RESULTS_DIR,
    SUPPORTED_METHODS,
    TOTAL_BASE_EXPERIMENTS,
    encoded_features,
    features_order,
)
from experiments.parameters import SEEDS as seeds

FeatureType = Literal["F", "D", "E", "B"]


@dataclass(frozen=True)
class BenchmarkConfig:
    learner: str
    methods: tuple[str, ...] = SUPPORTED_METHODS
    method_timeout_seconds: int = METHOD_TIMEOUT_SECONDS
    validate_rectangles: bool = False
    log_every: int = LOG_EVERY
    dice_method: str = DICE_METHOD
    dice_total_cfs: int = DICE_TOTAL_CFS
    dice_initialization: str = DICE_INITIALIZATION
    dice_maxiterations: int = DICE_MAXITERATIONS
    dice_thresh: float = DICE_THRESH
    dice_posthoc_sparsity_param: float = DICE_POSTHOC_SPARSITY
    legacy_queries: bool = False
    retrain_rf: bool = False


@dataclass(frozen=True)
class DatasetContext:
    full_df: pd.DataFrame
    X_reference: np.ndarray[Any, np.dtype[np.float64]]
    X_train: np.ndarray[Any, np.dtype[np.float64]]
    y_train: np.ndarray[Any, np.dtype[np.int64]]
    X_test: np.ndarray[Any, np.dtype[np.float64]]
    y_test: np.ndarray[Any, np.dtype[np.int64]]
    mapper: Any
    feature_names: list[str]
    outcome_name: str
    feature_types: list[FeatureType]
    train_feature_possible_values: list[list[float]]
    reference_feature_possible_values: list[list[float]]
    onehot_groups: list[list[int]]
    reference_source: str
    bound_min: np.ndarray[Any, np.dtype[np.float64]]
    bound_max: np.ndarray[Any, np.dtype[np.float64]]


@dataclass(frozen=True)
class DiceExplainer:
    explainer: Any
    feature_names: list[str]


class NumpyPredictAdapter:
    """Normalizes pandas inputs before delegating to the sklearn forest."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.classes_ = getattr(model, "classes_", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)

    @staticmethod
    def _to_numpy(X: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64)
        if isinstance(X, pd.Series):
            return X.to_numpy(dtype=np.float64).reshape(1, -1)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def predict(self, X: Any) -> np.ndarray[Any, np.dtype[np.int64]]:
        return self.model.predict(self._to_numpy(X))

    def predict_proba(self, X: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
        return self.model.predict_proba(self._to_numpy(X))


def parse_methods(raw_methods: str) -> tuple[str, ...]:
    methods: list[str] = []
    seen: set[str] = set()
    for token in raw_methods.split(","):
        method = token.strip().lower()
        if not method:
            continue
        if method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method '{method}'. Supported values: {', '.join(SUPPORTED_METHODS)}."
            )
        if method not in seen:
            seen.add(method)
            methods.append(method)
    if not methods:
        raise ValueError(
            f"--methods must contain at least one of: {', '.join(SUPPORTED_METHODS)}."
        )
    return tuple(methods)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--legacy-queries",
        action="store_true",
        help="Use training queries from the earlier experiment scripts.",
    )
    parser.add_argument(
        "--retrain-rf",
        action="store_true",
        help="Recreate the RF in the current sklearn version using the original seed and threshold rounding.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Resume selected methods using the exact queries, targets and timeout in this saved performances JSON.",
    )
    parser.add_argument(
        "--force-eece",
        action="store_true",
        help="With --resume-from and --methods eece, back up saved results and recompute EECE, retaining cached LiRE fallback results.",
    )
    parser.add_argument(
        "--experiment",
        type=int,
        default=1,
        help=f"Base experiment number to run (1-{TOTAL_BASE_EXPERIMENTS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run only the specified seed. Defaults to all configured seeds.",
    )
    parser.add_argument(
        "--learner", type=str, default="kdtree", choices=["kdtree", "bf"]
    )
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(SUPPORTED_METHODS),
        help=f"Comma-separated methods to run. Supported values: {', '.join(SUPPORTED_METHODS)}.",
    )
    parser.add_argument(
        "--method-timeout",
        type=int,
        default=METHOD_TIMEOUT_SECONDS,
        help="Wall-clock timeout in seconds applied to each method's counterfactual generation step.",
    )
    parser.add_argument(
        "--validate-rectangles",
        action="store_true",
        help="Validate CFMaps rectangles against the RF before building the index.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=LOG_EVERY,
        help="Print per-method query progress every N samples.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Skip seeds whose performances file already exists.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing performances file by rebuilding only incomplete methods and filling only missing rows.",
    )
    parser.add_argument(
        "--dice-method",
        default=DICE_METHOD,
        help="DiCE backend to use. Recommended: genetic.",
    )
    parser.add_argument(
        "--dice-total-cfs",
        type=int,
        default=1,
        help="Number of DiCE candidates requested per query.",
    )
    parser.add_argument(
        "--dice-initialization",
        default="kdtree",
        help="DiCE genetic initialisation strategy.",
    )
    parser.add_argument(
        "--dice-maxiterations",
        type=int,
        default=DICE_MAXITERATIONS,
        help="Maximum number of DiCE optimisation iterations per query.",
    )
    parser.add_argument(
        "--dice-thresh",
        type=float,
        default=DICE_THRESH,
        help="Convergence threshold for DiCE's genetic search.",
    )
    parser.add_argument(
        "--dice-posthoc-sparsity-param",
        type=float,
        default=DICE_POSTHOC_SPARSITY,
        help="Post-hoc sparsity search for DiCE. Disabled by default for exact RF validation.",
    )
    return parser


def build_config(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        learner=args.learner,
        legacy_queries=args.legacy_queries,
        retrain_rf=args.retrain_rf,
        methods=parse_methods(args.methods),
        method_timeout_seconds=args.method_timeout,
        validate_rectangles=args.validate_rectangles,
        log_every=args.log_every,
        dice_method=args.dice_method,
        dice_total_cfs=args.dice_total_cfs,
        dice_initialization=args.dice_initialization,
        dice_maxiterations=args.dice_maxiterations,
        dice_thresh=args.dice_thresh,
        dice_posthoc_sparsity_param=args.dice_posthoc_sparsity_param,
    )


def format_duration(total_seconds: float) -> str:
    seconds = int(round(total_seconds))
    days, seconds = divmod(seconds, 24 * 3600)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or parts:
        parts.append(f"{hours}h")
    if minutes or parts:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def estimate_max_runtime(
    config: BenchmarkConfig,
    n_samples: int = N_SAMPLES,
    n_seeds: int = len(seeds),
) -> tuple[float, float]:
    explain_methods = len(config.methods)
    per_seed_seconds = explain_methods * n_samples * config.method_timeout_seconds
    return per_seed_seconds, per_seed_seconds * n_seeds


def write_results(path: Path, results: list[dict[str, Any]]) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(results, indent=4), encoding="utf-8")
    tmp_path.replace(path)


def check_rf(json_path: Path, global_perf: dict[str, Any]) -> None:
    exp_path = Path(str(json_path).replace("performances", "experiment"))
    with exp_path.open("r", encoding="utf-8") as handle:
        perf = json.load(handle)
    global_perf["objective"] = perf.get("objective", 6)
    global_perf["certification_limit"] = perf.get("certification_limit")
    assert np.isclose(perf["rf_train_accuracy"], global_perf["rf_train_accuracy"])
    assert np.isclose(perf["rf_test_accuracy"], global_perf["rf_test_accuracy"])


def check_exists(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
    file: str = "performances",
) -> bool:
    file_path = (
        RESULTS_DIR
        / f"{file}_{dataset_name}_estimators{n_estimators}_depth{max_depth}_seed{seed}.json"
    )
    return file_path.exists()


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def validate_rectangle(
    rect: HRectangle,
    rf: RandomForestClassifier,
    ba_tree: BornAgainTree,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
) -> None:
    samples = generate_samples_in_rectangle(
        n_samples=10,
        lb=rect.lb,
        ub=rect.ub,
        X_train=X_train,
    )
    if len(samples) == 0:
        return
    preds = rf.predict(samples)  # type: ignore[arg-type]
    if not bool(np.all(preds == rect.class_label)):
        ba_preds = ba_tree.predict(samples)  # type: ignore[arg-type]
        print(
            f"Warning: CF-Maps rectangle {rect.name} failed validation. RF: {preds}, BA: {ba_preds}, Rect: {rect}"
        )


def cost_function(
    x_orig: np.ndarray[Any, np.dtype[np.float64]],
    x_cf: np.ndarray[Any, np.dtype[np.float64]],
    onehot_groups: list[list[int]] | None = None,
    norm: int = 1,
) -> float:
    one_hot_cost = 0.0
    if onehot_groups:
        assert all(np.sum(x_orig[group]) == 1.0 for group in onehot_groups)
        assert all(np.sum(x_cf[group]) == 1.0 for group in onehot_groups)
        one_hot_cost = sum(
            np.argmax(x_orig[group]) != np.argmax(x_cf[group])
            for group in onehot_groups
        )
    if norm == 1:
        return float(np.sum(np.abs(x_orig - x_cf))) - float(one_hot_cost)
    if norm == 2:
        return float(np.sqrt(np.sum((x_orig - x_cf) ** 2) - one_hot_cost))
    raise ValueError(f"Unsupported norm: {norm}")


def get_dice_continuous_features(
    feature_names: list[str],
    feature_types: list[str],
) -> list[str]:
    continuous = [
        feature_name
        for feature_name, feature_type in zip(
            feature_names, feature_types, strict=False
        )
        if feature_type == "F"
    ]
    return continuous if continuous else feature_names


def get_reference_dataset_path(dataset_name: str) -> Path:
    dataset_dir = BA_DATASETS_DIR / dataset_name
    if dataset_name in encoded_features:
        return dataset_dir / f"{dataset_name}.fixed.full.csv"
    return dataset_dir / f"{dataset_name}.full.csv"


def build_dataset_context(
    spec: ExperimentSpec, *, need_mapper: bool = True
) -> DatasetContext:
    typed_path = BA_DATASETS_DIR / spec.dataset_name / f"{spec.dataset_name}.csv"
    mapper = None
    if need_mapper:
        _, _, mapper = load_dataset_and_mapper(
            dataset_path=str(typed_path), dataset_name=spec.dataset_name
        )
    X_train, y_train, X_test, y_test = load_dataset(
        spec.dataset_name,
        n_estimators=spec.n_estimators,
        max_depth=spec.max_depth,
        seed=spec.seed,
    )
    reference_path = get_reference_dataset_path(spec.dataset_name)
    full_df = pd.read_csv(reference_path)
    feature_names = full_df.columns[:-1].tolist()
    outcome_name = str(full_df.columns[-1])
    X_reference = full_df[feature_names].to_numpy(dtype=np.float64)
    feature_types, train_feature_possible_values = get_feature_data(
        X_train, str(typed_path)
    )
    _, reference_feature_possible_values = get_feature_data(
        X_reference, str(typed_path)
    )
    bound_min, bound_max = get_feature_bounds_from_dataset(X_reference)
    return DatasetContext(
        full_df=full_df,
        X_reference=X_reference,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        mapper=mapper,
        feature_names=feature_names,
        outcome_name=outcome_name,
        feature_types=feature_types,
        train_feature_possible_values=train_feature_possible_values,
        reference_feature_possible_values=reference_feature_possible_values,
        onehot_groups=parse_onehot_groups(encoded_features.get(spec.dataset_name)),
        reference_source=reference_path.name,
        bound_min=bound_min,
        bound_max=bound_max,
    )


def train_rf(
    dataset_name: str,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    y_train: np.ndarray[Any, np.dtype[np.int64]],
    seed: int,
    n_estimators: int,
    max_depth: int,
    *,
    retrain: bool = False,
) -> RandomForestClassifier:
    if retrain:
        # Same training and threshold preprocessing as BAExperiments.run_experiment.
        from sklearn import __version__ as sklearn_version

        print(f"Recreating RF with sklearn={sklearn_version}, seed={seed}")
        rf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=seed
        ).fit(X_train, y_train)
        feature_types, _ = get_feature_data(
            X_train, str(BA_DATASETS_DIR / dataset_name / f"{dataset_name}.csv")
        )
        return round_rf_thresholds(
            rf,
            feature_types=feature_types,
            encoded_features_str=encoded_features.get(dataset_name),
        )
    model_path = get_rf_model_path(
        dataset_name=dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Random forest model not found: {model_path}. "
            "Run BAExperiments.py first to save models in experiments/forests."
        )
    return joblib.load(model_path)


def _reorder_mapper_if_needed(mapper: Any, dataset_name: str) -> Any:
    reorder = any(feature.is_one_hot_encoded for feature in mapper.values())
    if not reorder:
        return mapper
    from ocean.abc import Mapper

    mapping = {feature: mapper[feature] for feature in features_order[dataset_name][0]}  # type: ignore[index]
    columns = features_order[dataset_name][1]
    return Mapper(mapping, columns=columns)  # type: ignore[call-arg]


def build_mip_explainer(
    rf: RandomForestClassifier,
    mapper: Any,
    global_perf: dict[str, Any],
    dataset_name: str,
) -> tuple[Any | None, dict[str, Any]]:
    mapper = _reorder_mapper_if_needed(mapper, dataset_name)
    start = time.perf_counter()
    try:
        try:
            from ocean import MixedIntegerProgramExplainer as MIPExplainer
        except ImportError as exc:
            raise RuntimeError(
                "OCEAN is not installed in the selected environment. Install it or omit `mip` from --methods."
            ) from exc
        mip_explainer = MIPExplainer(rf, mapper=mapper)
    except Exception as exc:
        global_perf["mip_build_time"] = time.perf_counter() - start
        global_perf["mip_build_error"] = f"{type(exc).__name__}: {exc}"
        return None, global_perf
    global_perf["mip_build_time"] = time.perf_counter() - start
    global_perf["mip_build_error"] = None
    return mip_explainer, global_perf


def explain_with_mip(
    mip_explainer: Any,
    x: np.ndarray[Any, np.dtype[np.float64]],
    aim_label: int,
    rf: RandomForestClassifier,
    norm: int = 1,
    onehot_groups: list[list[int]] | None = None,
    method_timeout_seconds: int = METHOD_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    def _explain() -> Any:
        try:
            return mip_explainer.explain(
                x,
                y=aim_label,
                norm=norm,
                max_time=method_timeout_seconds,
                random_seed=42,
                num_workers=8,
            )
        finally:
            mip_explainer.cleanup()

    timed = run_with_timeout(_explain, timeout_seconds=method_timeout_seconds)
    if not timed.completed:
        return {
            "mip_explain_time": timed.elapsed,
            "mip_cost": float("inf"),
            "mip_valid": False,
            "mip_cf": None,
            "mip_error": timed.error,
        }

    x_cf = timed.value
    if x_cf is None:
        return {
            "mip_explain_time": timed.elapsed,
            "mip_cost": float("inf"),
            "mip_valid": False,
            "mip_cf": None,
            "mip_error": None,
        }

    try:
        x_cf_np = np.asarray(x_cf.to_numpy(), dtype=np.float64).reshape(-1)
        if x_cf_np.shape != x.shape:
            raise ValueError(
                f"Unexpected MIP counterfactual shape {x_cf_np.shape}; expected {x.shape}."
            )
        if not bool(np.all(np.isfinite(x_cf_np))):
            raise ValueError("MIP counterfactual contains non-finite values.")
        cost = cost_function(x, x_cf_np, onehot_groups=onehot_groups, norm=norm)
        return {
            "mip_explain_time": timed.elapsed,
            "mip_cost": cost,
            "mip_valid": True,
            "mip_cf": x_cf_np.tolist(),
            "mip_error": None,
        }
    except Exception as exc:
        return {
            "mip_explain_time": timed.elapsed,
            "mip_cost": float("inf"),
            "mip_valid": False,
            "mip_cf": None,
            "mip_error": f"{type(exc).__name__}: {exc}",
        }


def explain_with_ftweak(
    rf: RandomForestClassifier,
    x: np.ndarray[Any, np.dtype[np.float64]],
    aim_label: int,
    feature_types: list[FeatureType],
    epsilon: float = 0.1,
    onehot_groups: list[list[int]] | None = None,
    method_timeout_seconds: int = METHOD_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    timed = run_with_timeout(
        lambda: feature_tweaking(  # type: ignore[misc]
            rf,
            x,
            range(len(rf.classes_)),  # type: ignore[arg-type]
            aim_label,
            epsilon,
            cost_function,
            ftypes=feature_types,
            onehot_groups=onehot_groups,
        ),
        timeout_seconds=method_timeout_seconds,
    )
    if not timed.completed:
        return {
            "ftweak_explain_time": timed.elapsed,
            "ftweak_cost": float("inf"),
            "ftweak_valid": False,
            "ftweak_cf": None,
            "ftweak_error": timed.error,
        }

    x_cf = timed.value
    if x_cf is None:
        return {
            "ftweak_explain_time": timed.elapsed,
            "ftweak_cost": float("inf"),
            "ftweak_valid": False,
            "ftweak_cf": None,
            "ftweak_error": None,
        }

    try:
        x_cf_np = np.asarray(x_cf, dtype=np.float64)
        cost = cost_function(x, x_cf_np, onehot_groups=onehot_groups, norm=1)
        valid = bool(int(rf.predict(x_cf_np.reshape(1, -1))[0]) == aim_label)  # type: ignore[arg-type]
        return {
            "ftweak_explain_time": timed.elapsed,
            "ftweak_cost": cost,
            "ftweak_valid": valid,
            "ftweak_cf": x_cf_np.tolist(),
            "ftweak_error": None,
        }
    except Exception as exc:
        return {
            "ftweak_explain_time": timed.elapsed,
            "ftweak_cost": float("inf"),
            "ftweak_valid": False,
            "ftweak_cf": None,
            "ftweak_error": f"{type(exc).__name__}: {exc}",
        }


def _build_cfmaps_impl(
    spec: ExperimentSpec,
    dataset_context: DatasetContext,
    learner: str,
    rf: RandomForestClassifier,
    validate_rectangles: bool,
) -> tuple[CFMapsGenerator, dict[str, Any]]:
    tree_path = get_ba_tree_path(
        dataset_name=spec.dataset_name,
        n_estimators=spec.n_estimators,
        max_depth=spec.max_depth,
        seed=spec.seed,
    )
    ba_tree = parse_ba_tree_file(tree_path)
    fmin, fmax = get_feature_bounds_from_dataset(dataset_context.X_train)
    rectangles = get_hyper_rectangles_from_ba_tree(
        ba_tree, fmin, fmax, include_uncertified=True
    )

    if validate_rectangles:
        for rect_list in rectangles:
            for rect in rect_list:
                if rect.certified:
                    validate_rectangle(rect, rf, ba_tree, dataset_context.X_train)

    bounds = [
        (float(fmin[i]), float(fmax[i]))
        for i in range(dataset_context.X_train.shape[1])
    ]
    cf = CFMapsGenerator(
        rectangles=rectangles,
        norm=1,
        bounds=bounds,
        feature_types=dataset_context.feature_types,
        feature_possible_values=dataset_context.train_feature_possible_values,
        data=dataset_context.X_train,
        onehot_groups=dataset_context.onehot_groups,
    )
    if learner == "kdtree":
        cf.train_kdtree()
    elif learner == "bf":
        cf.train_brute_force()
    else:
        raise ValueError(f"Unsupported learner: {learner}")

    return cf, {
        "cfmaps_n_regions": int(sum(len(rects) for rects in cf.rectangles)),  # type: ignore[arg-type]
    }


def build_cfmaps(
    n_estimators: int,
    max_depth: int,
    dataset_name: str,
    seed: int,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[FeatureType],
    feature_possible_values: list[list[float]] | None,
    learner: str,
    rf: RandomForestClassifier,
    onehot_groups: list[list[int]] | None = None,
    validate_rectangles: bool = False,
) -> tuple[CFMapsGenerator | None, dict[str, Any]]:
    dataset_context = DatasetContext(
        full_df=pd.DataFrame(),
        X_reference=X_train,
        X_train=X_train,
        y_train=np.empty(0, dtype=np.int64),
        X_test=np.empty((0, X_train.shape[1]), dtype=np.float64),
        y_test=np.empty(0, dtype=np.int64),
        mapper=None,
        feature_names=[],
        outcome_name="",
        feature_types=feature_types,
        train_feature_possible_values=feature_possible_values
        or [[] for _ in feature_types],
        reference_feature_possible_values=feature_possible_values
        or [[] for _ in feature_types],
        onehot_groups=onehot_groups or [],
        reference_source="",
        bound_min=np.min(X_train, axis=0),
        bound_max=np.max(X_train, axis=0),
    )
    spec = ExperimentSpec(dataset_name, n_estimators, max_depth, seed)
    start = time.perf_counter()
    try:
        cf, extra_metrics = _build_cfmaps_impl(
            spec=spec,
            dataset_context=dataset_context,
            learner=learner,
            rf=rf,
            validate_rectangles=validate_rectangles,
        )
    except Exception as exc:
        return None, {
            "cfmaps_build_time": time.perf_counter() - start,
            "cfmaps_build_error": f"{type(exc).__name__}: {exc}",
        }
    metrics: dict[str, Any] = {
        "cfmaps_build_time": time.perf_counter() - start,
        "cfmaps_build_error": None,
    }
    metrics.update(extra_metrics)
    return cf, metrics


def explain_with_cfmaps(
    cf: CFMapsGenerator,
    x: np.ndarray[Any, np.dtype[np.float64]],
    aim_label: int,
    rf: RandomForestClassifier,
    onehot_groups: list[list[int]] | None = None,
    method_timeout_seconds: int = METHOD_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    timed = run_with_timeout(
        lambda: (
            cf.explain_with_bounds(x, desired_class=aim_label)
            if cf.certification_limit is not None or cf.uncertified_generator is not None
            else cf.explain(x, desired_class=aim_label)
        ),
        timeout_seconds=method_timeout_seconds,
    )
    if not timed.completed:
        return {
            "cfmaps_explain_time": timed.elapsed,
            "cfmaps_cost": float("inf"),
            "cfmaps_valid": False,
            "cfmaps_cf": None,
            "cfmaps_error": timed.error,
        }

    x_cf = timed.value
    bounds = {}
    if isinstance(x_cf, dict):
        bounds = {
            f"cfmaps_{key}": x_cf[key]
            for key in ("lower_bound", "upper_bound", "certified_optimal")
        }
        x_cf = x_cf["counterfactual"]
    if x_cf is None:
        return {
            "cfmaps_explain_time": timed.elapsed,
            "cfmaps_cost": float("inf"),
            "cfmaps_valid": False,
            "cfmaps_cf": None,
            "cfmaps_error": None,
        }

    try:
        x_cf_np = np.asarray(x_cf, dtype=np.float64)
        cost = cost_function(x, x_cf_np, onehot_groups=onehot_groups, norm=1)
        return {
            "cfmaps_explain_time": timed.elapsed,
            "cfmaps_cost": cost,
            **bounds,
            "cfmaps_valid": True,
            "cfmaps_cf": x_cf_np.tolist(),
            "cfmaps_error": None,
        }
    except Exception as exc:
        return {
            "cfmaps_explain_time": timed.elapsed,
            "cfmaps_cost": float("inf"),
            "cfmaps_valid": False,
            "cfmaps_cf": None,
            "cfmaps_error": f"{type(exc).__name__}: {exc}",
        }


def _build_lire_explainer_impl(
    rf: RandomForestClassifier,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[FeatureType],
    feature_possible_values: list[list[float]] | None,
    onehot_groups: list[list[int]] | None,
) -> tuple[CFMapsGenerator, dict[str, Any]]:
    lire = CFMapsGenerator(
        rf,
        norm=1,
        feature_types=feature_types,
        backend="lire",
        feature_possible_values=feature_possible_values,
        data=X_train,
        onehot_groups=onehot_groups,
    )
    lire.train_brute_force()
    return lire, {
        "lire_n_regions": int(sum(len(v) for v in lire.rectangles.values())),  # type: ignore[union-attr]
    }


def build_lire_explainer(
    rf: RandomForestClassifier,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[FeatureType],
    feature_possible_values: list[list[float]] | None,
    onehot_groups: list[list[int]] | None = None,
) -> tuple[CFMapsGenerator | None, dict[str, Any]]:
    start = time.perf_counter()
    try:
        lire, extra_metrics = _build_lire_explainer_impl(
            rf=rf,
            X_train=X_train,
            feature_types=feature_types,
            feature_possible_values=feature_possible_values,
            onehot_groups=onehot_groups,
        )
    except Exception as exc:
        return None, {
            "lire_build_time": time.perf_counter() - start,
            "lire_build_error": f"{type(exc).__name__}: {exc}",
        }
    metrics: dict[str, Any] = {
        "lire_build_time": time.perf_counter() - start,
        "lire_build_error": None,
    }
    metrics.update(extra_metrics)
    return lire, metrics


def explain_with_lire(
    lire: CFMapsGenerator,
    x: np.ndarray[Any, np.dtype[np.float64]],
    aim_label: int,
    rf: RandomForestClassifier,
    onehot_groups: list[list[int]] | None = None,
    method_timeout_seconds: int = METHOD_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    timed = run_with_timeout(
        lambda: lire.explain(x, desired_class=aim_label),
        timeout_seconds=method_timeout_seconds,
    )
    if not timed.completed:
        return {
            "lire_explain_time": timed.elapsed,
            "lire_cost": float("inf"),
            "lire_valid": False,
            "lire_cf": None,
            "lire_error": timed.error,
        }

    x_cf = timed.value
    if x_cf is None:
        return {
            "lire_explain_time": timed.elapsed,
            "lire_cost": float("inf"),
            "lire_valid": False,
            "lire_cf": None,
            "lire_error": None,
        }

    try:
        x_cf_np = np.asarray(x_cf, dtype=np.float64)
        cost = cost_function(x, x_cf_np, onehot_groups=onehot_groups, norm=1)
        valid = bool(int(rf.predict(x_cf_np.reshape(1, -1))[0]) == aim_label)  # type: ignore[arg-type]
        return {
            "lire_explain_time": timed.elapsed,
            "lire_cost": cost,
            "lire_valid": valid,
            "lire_cf": x_cf_np.tolist(),
            "lire_error": None,
        }
    except Exception as exc:
        return {
            "lire_explain_time": timed.elapsed,
            "lire_cost": float("inf"),
            "lire_valid": False,
            "lire_cf": None,
            "lire_error": f"{type(exc).__name__}: {exc}",
        }


def _build_dice_explainer_impl(
    rf: RandomForestClassifier,
    dataset_context: DatasetContext,
    method: str,
) -> tuple[DiceExplainer, dict[str, Any]]:
    try:
        from dice_ml import Data, Dice, Model
    except ImportError as exc:
        raise RuntimeError(
            "DiCE is not installed in the selected environment. Install `dice-ml` or omit `dice` from --methods."
        ) from exc

    adapter = NumpyPredictAdapter(rf)
    continuous_features = get_dice_continuous_features(
        dataset_context.feature_names,
        dataset_context.feature_types,
    )
    data = Data(
        dataframe=dataset_context.full_df,
        continuous_features=continuous_features,
        outcome_name=dataset_context.outcome_name,
    )
    model = Model(model=adapter, backend="sklearn", model_type="classifier")
    explainer = Dice(data, model, method=method)
    return DiceExplainer(
        explainer=explainer, feature_names=dataset_context.feature_names
    ), {
        "dice_method": method,
        "dice_reference_source": dataset_context.reference_source,
        "dice_reference_samples": int(len(dataset_context.X_reference)),
    }


def build_dice_explainer(
    rf: RandomForestClassifier,
    dataset_context: DatasetContext,
    method: str,
) -> tuple[DiceExplainer | None, dict[str, Any]]:
    start = time.perf_counter()
    try:
        explainer, extra_metrics = _build_dice_explainer_impl(
            rf=rf,
            dataset_context=dataset_context,
            method=method,
        )
    except Exception as exc:
        return None, {
            "dice_build_time": time.perf_counter() - start,
            "dice_build_error": f"{type(exc).__name__}: {exc}",
            "dice_method": method,
            "dice_reference_source": dataset_context.reference_source,
            "dice_reference_samples": int(len(dataset_context.X_reference)),
        }
    metrics: dict[str, Any] = {
        "dice_build_time": time.perf_counter() - start,
        "dice_build_error": None,
        "dice_method": method,
        "dice_reference_source": dataset_context.reference_source,
        "dice_reference_samples": int(len(dataset_context.X_reference)),
    }
    metrics.update(extra_metrics)
    return explainer, metrics


def explain_with_dice(
    explainer: DiceExplainer,
    query: np.ndarray[Any, np.dtype[np.float64]],
    target_label: int,
    dataset_context: DatasetContext,
    rf: RandomForestClassifier,
    config: BenchmarkConfig,
    seed: int,
) -> dict[str, Any]:
    query_df = pd.DataFrame([query], columns=explainer.feature_names)

    def _explain() -> Any:
        np.random.seed(seed)
        cf_explanations = explainer.explainer.generate_counterfactuals(
            query_df,
            total_CFs=config.dice_total_cfs,
            desired_class=target_label,
            verbose=False,
            initialization=config.dice_initialization,
            maxiterations=config.dice_maxiterations,
            thresh=config.dice_thresh,
            posthoc_sparsity_param=config.dice_posthoc_sparsity_param,
        )
        cf_df = cf_explanations.cf_examples_list[0].final_cfs_df
        candidates: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        if cf_df is not None and len(cf_df) > 0:
            for _, cf_row in cf_df.iterrows():
                candidates.append(
                    cf_row[explainer.feature_names].to_numpy(dtype=np.float64)
                )
        return candidates

    timed = run_with_timeout(_explain, timeout_seconds=config.method_timeout_seconds)
    if not timed.completed:
        return {
            "dice_target_label": target_label,
            "dice_explain_time": timed.elapsed,
            "dice_cost": float("inf"),
            "dice_valid": False,
            "dice_cf": None,
            "dice_error": timed.error,
        }

    try:
        candidates = timed.value or []
        best_candidate, best_cost, best_valid = select_best_projected_candidate(
            query=query,
            candidates=candidates,
            target_label=target_label,
            rf=rf,
            feature_types=dataset_context.feature_types,
            feature_possible_values=dataset_context.reference_feature_possible_values,
            onehot_groups=dataset_context.onehot_groups,
            bounds=(dataset_context.bound_min, dataset_context.bound_max),
            cost_fn=lambda x_orig, x_cf, onehot: cost_function(
                x_orig, x_cf, onehot_groups=onehot, norm=1
            ),
        )
        return {
            "dice_target_label": target_label,
            "dice_explain_time": timed.elapsed,
            "dice_cost": best_cost,
            "dice_valid": best_valid,
            "dice_cf": None if best_candidate is None else best_candidate.tolist(),
            "dice_error": None,
        }
    except Exception as exc:
        return {
            "dice_target_label": target_label,
            "dice_explain_time": timed.elapsed,
            "dice_cost": float("inf"),
            "dice_valid": False,
            "dice_cf": None,
            "dice_error": f"{type(exc).__name__}: {exc}",
        }


def explain_with_eece(explainer, x, target_label, rf, context, timeout):
    timed = run_with_timeout(
        lambda: query_eece(
            explainer,
            x,
            target_label,
            rf,
            context.feature_types,
            context.train_feature_possible_values,
            context.onehot_groups,
            np.min(context.X_train, axis=0),
            np.max(context.X_train, axis=0),
            lambda original, cf, groups: cost_function(original, cf, groups, norm=1),
        ),
        timeout_seconds=timeout,
    )
    if not timed.completed:
        result = unavailable_result("eece", timed.error or "EECE query failed")
        result["eece_explain_time"] = timed.elapsed
        return result
    answer = timed.value
    return {
        "eece_explain_time": answer["eece_time_seconds"],
        "eece_cost": answer["eece_distance"] if answer["eece_valid"] else float("inf"),
        "eece_cf": answer["eece_counterfactual"],
        **{
            key: answer[key]
            for key in ("eece_valid", "eece_rf_valid", "eece_feasible", "eece_error")
        },
    }


def apply_eece_lire_fallback(row: dict[str, Any]) -> bool:
    """Replace an invalid EECE answer with its paired LiRE answer, once."""
    if row.get("eece_valid") or row.get("eece_fallback_applied"):
        return False
    if row.get("lire_explain_time") is None:
        raise ValueError("EECE fallback requires a completed LiRE query")
    raw = {k: v for k, v in row.items() if k.startswith("eece_")}
    valid = bool(row.get("lire_valid")) and row.get("lire_cf") is not None
    row.update(
        eece_raw_result=raw,
        eece_fallback_applied=True,
        eece_fallback_method="lire",
        eece_fallback_seconds=float(row["lire_explain_time"]),
        eece_explain_time=float(raw.get("eece_explain_time") or 0.0)
        + float(row["lire_explain_time"]),
        eece_cf=row.get("lire_cf"),
        eece_cost=row.get("lire_cost", float("inf")) if valid else float("inf"),
        eece_valid=valid,
        eece_error=None
        if valid
        else row.get("lire_error") or "LiRE fallback returned no valid counterfactual",
    )
    # LiRE's validator supplies the final validity; retain EECE's separate raw
    # feasibility/RF checks only inside eece_raw_result, where they belong.
    row.pop("eece_rf_valid", None)
    row.pop("eece_feasible", None)
    return True


def update_eece_fallback_build_time(header: dict[str, Any]) -> None:
    """Include LiRE preprocessing once when the EECE method uses the fallback."""
    if header.get("lire_build_time") is None:
        raise ValueError("Missing LiRE preprocessing time for EECE fallback")
    header.setdefault("eece_raw_build_time", header["eece_build_time"])
    header["eece_lire_build_time"] = header["lire_build_time"]
    header["eece_build_time"] = (
        header["eece_raw_build_time"] + header["eece_lire_build_time"]
    )
    header["eece_fallback_method"] = "lire"


def unavailable_result(
    method: str,
    error: str,
    target_label: int | None = None,
) -> dict[str, Any]:
    if method == "eece":
        return {
            "eece_explain_time": None,
            "eece_cost": float("inf"),
            "eece_valid": False,
            "eece_cf": None,
            "eece_error": error,
        }
    if method == "mip":
        return {
            "mip_explain_time": None,
            "mip_cost": float("inf"),
            "mip_cf": None,
            "mip_error": error,
        }
    if method == "cfmaps":
        return {
            "cfmaps_explain_time": None,
            "cfmaps_cost": float("inf"),
            "cfmaps_cf": None,
            "cfmaps_error": error,
        }
    if method == "ftweak":
        return {
            "ftweak_explain_time": None,
            "ftweak_cost": float("inf"),
            "ftweak_valid": False,
            "ftweak_cf": None,
            "ftweak_error": error,
        }
    if method == "lire":
        return {
            "lire_explain_time": None,
            "lire_cost": float("inf"),
            "lire_valid": False,
            "lire_cf": None,
            "lire_error": error,
        }
    if method == "dice":
        return {
            "dice_target_label": target_label,
            "dice_explain_time": None,
            "dice_cost": float("inf"),
            "dice_valid": False,
            "dice_cf": None,
            "dice_error": error,
        }
    raise ValueError(f"Unsupported method: {method}")


def method_has_build_phase(method: str) -> bool:
    return method != "ftweak"


def get_method_build_time_key(method: str) -> str:
    return f"{method}_build_time"


def get_method_build_error_key(method: str) -> str:
    return f"{method}_build_error"


def get_method_explain_time_key(method: str) -> str:
    return f"{method}_explain_time"


def row_needs_method_resume(row: dict[str, Any], method: str) -> bool:
    explain_key = get_method_explain_time_key(method)
    return (
        explain_key not in row
        or row.get(explain_key) is None
        or (
            method == "eece"
            and not row.get("eece_valid")
            and not row.get("eece_fallback_applied")
        )
    )


def method_build_needs_retry(global_row: dict[str, Any], method: str) -> bool:
    if not method_has_build_phase(method):
        return False
    return get_method_build_time_key(method) not in global_row or global_row.get(
        get_method_build_error_key(method)
    ) not in {None, ""}


def method_needs_resume(results: list[dict[str, Any]], method: str) -> bool:
    if not results:
        return True
    if method_build_needs_retry(results[0], method):
        return True
    return any(row_needs_method_resume(row, method) for row in results[1:])


def load_existing_results(
    json_path: Path,
    expected_rows: int,
) -> list[dict[str, Any]]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected performances JSON structure: {json_path}")
    results: list[dict[str, Any]] = []
    for entry in payload:
        results.append(entry if isinstance(entry, dict) else {})
    if not results:
        results = [{}]
    if len(results) < expected_rows + 1:
        results.extend({} for _ in range(expected_rows + 1 - len(results)))
    elif len(results) > expected_rows + 1:
        raise ValueError(
            f"{json_path.name} has {len(results) - 1} rows, expected {expected_rows}."
        )
    return results


def update_build_metrics(
    global_row: dict[str, Any],
    metrics: dict[str, Any],
    *,
    force: bool,
) -> None:
    if force:
        global_row.update(metrics)
        return
    for key, value in metrics.items():
        global_row.setdefault(key, value)


def log_method_progress(
    row_idx: int,
    rows_total: int,
    method: str,
    result: dict[str, Any],
    config: BenchmarkConfig,
) -> None:
    if row_idx != 1 and row_idx % config.log_every != 0 and row_idx != rows_total:
        return
    time_key = f"{method}_explain_time"
    cost_key = f"{method}_cost"
    cf_key = f"{method}_cf"
    time_value = result.get(time_key)
    cost_value = result.get(cost_key)
    time_label = "n/a" if time_value is None else f"{float(time_value):.4f}s"
    cost_label = "inf" if cost_value is None else f"{float(cost_value):.4f}"
    if method in IMPLICIT_VALID_METHODS:
        if result.get(f"{method}_error") not in {None, ""}:
            status_label = f"error={result.get(f'{method}_error')}"
        else:
            status_label = f"valid={True if result.get(cf_key) is not None else False}"
    else:
        status_label = f"valid={result.get(f'{method}_valid')}"
    print(
        f"\t    query {row_idx:4d}/{rows_total} {method:10s}: "
        f"time={time_label} cost={cost_label} {status_label}"
    )


def run_seed(
    spec: ExperimentSpec,
    config: BenchmarkConfig,
    resume: bool = False,
    *,
    json_path: Path | None = None,
    use_saved_queries: bool = False,
    force_eece: bool = False,
) -> None:
    json_path = json_path or (
        RESULTS_DIR
        / f"performances_{spec.dataset_name}_estimators{spec.n_estimators}_depth{spec.max_depth}_seed{spec.seed}.json"
    )
    dataset_context = build_dataset_context(spec, need_mapper="mip" in config.methods)
    rf = train_rf(
        spec.dataset_name,
        dataset_context.X_train,
        dataset_context.y_train,
        seed=spec.seed,
        n_estimators=spec.n_estimators,
        max_depth=spec.max_depth,
        retrain=config.retrain_rf,
    )

    global_perf: dict[str, Any] = {
        "rf_train_accuracy": float(
            rf.score(dataset_context.X_train, dataset_context.y_train)
        ),
        "rf_test_accuracy": float(
            rf.score(dataset_context.X_test, dataset_context.y_test)
        ),
        "selected_methods": list(config.methods),
        "method_timeout_seconds": config.method_timeout_seconds,
    }
    check_rf(json_path, global_perf)

    resume_existing = resume and json_path.exists()
    if use_saved_queries:
        if not resume_existing:
            raise ValueError(
                "Saved-query mode requires an existing result file and resume=True"
            )
        results = json.loads(json_path.read_text())
        samples = np.asarray([row["query"] for row in results[1:]], dtype=np.float64)
    else:
        source = "X_train" if config.legacy_queries else "X_test"
        global_perf["x_source"] = source
        samples = get_samples(
            getattr(dataset_context, source), n_samples=N_SAMPLES, random_state=spec.seed
        )
        results = (
            load_existing_results(json_path, expected_rows=len(samples))
            if resume_existing
            else [global_perf, *({} for _ in samples)]
        )
        if resume_existing and results[0].get("x_source", "X_train") != source:
            raise ValueError("Query split mismatch. Use --legacy-queries for older training runs.")
    sample_labels = np.asarray(rf.predict(samples), dtype=np.int64)
    classes = [int(label) for label in rf.classes_.tolist()]
    if use_saved_queries:
        for index, (row, label) in enumerate(zip(results[1:], sample_labels), start=1):
            if row["query_label"] != int(label):
                raise ValueError(
                    f"{json_path.name}: query {index} has saved label {row['query_label']}, "
                    f"but the benchmark forest predicts {int(label)}. "
                    "Verify the forest, preprocessing and saved results belong to the same run; "
                    "do not overwrite the saved query labels."
                )
            if row["target_label"] not in classes:
                raise ValueError(
                    f"{json_path.name}: query {index} has target {row['target_label']}, "
                    f"which is absent from loaded forest classes {classes}."
                )
    if resume_existing and (
        results[0].get("objective", 6) != global_perf.get("objective", 6)
        or results[0].get("certification_limit") != global_perf.get("certification_limit")
    ):
        raise ValueError("Extraction settings changed. Start a fresh benchmark without --resume.")
    if force_eece:
        # Reset only after the saved forest/query consistency checks pass.
        backup = json_path.with_suffix(f".json.{time.time_ns()}.bak")
        with backup.open("xb") as handle:
            handle.write(json_path.read_bytes())
        print(f"Previous results backed up to {backup}")
        for row in results:
            for key in list(row):
                if key.startswith("eece_"):
                    del row[key]
    if resume_existing:
        global_perf["selected_methods"] = list(
            dict.fromkeys([*results[0].get("selected_methods", []), *config.methods])
        )
        results[0].update(global_perf)

    methods_to_run = [
        method
        for method in config.methods
        if not resume_existing or method_needs_resume(results, method)
    ]
    if resume_existing and not methods_to_run:
        write_results(json_path, results)
        print(f"\t[CF-Maps] seed={spec.seed} already complete, nothing to resume.")
        return

    explainers: dict[str, Any] = {}
    if "eece" in methods_to_run and (
        method_build_needs_retry(results[0], "eece")
        or any(row.get("eece_explain_time") is None for row in results[1:])
    ):
        explainer, metrics = build_eece(
            rf,
            dataset_context.X_train,
            dataset_context.feature_names,
            dataset_context.feature_types,
        )
        metrics = dict(metrics)
        metrics["eece_build_time"] = metrics.pop("eece_build_seconds")
        update_build_metrics(
            results[0],
            metrics,
            force=not resume_existing or method_build_needs_retry(results[0], "eece"),
        )
        explainers["eece"] = explainer
    if "mip" in methods_to_run:
        refresh_build_metrics = not resume_existing or method_build_needs_retry(
            results[0], "mip"
        )
        mip_explainer, mip_metrics = build_mip_explainer(
            rf,
            dataset_context.mapper,
            {},
            spec.dataset_name,
        )
        update_build_metrics(results[0], mip_metrics, force=refresh_build_metrics)
        explainers["mip"] = mip_explainer
    if "cfmaps" in methods_to_run:
        refresh_build_metrics = not resume_existing or method_build_needs_retry(
            results[0], "cfmaps"
        )
        cf_explainer, cf_metrics = build_cfmaps(
            spec.n_estimators,
            spec.max_depth,
            spec.dataset_name,
            spec.seed,
            dataset_context.X_train,
            dataset_context.feature_types,
            dataset_context.train_feature_possible_values,
            config.learner,
            rf,
            onehot_groups=dataset_context.onehot_groups,
            validate_rectangles=config.validate_rectangles,
        )
        update_build_metrics(results[0], cf_metrics, force=refresh_build_metrics)
        if cf_explainer is not None and config.learner == "kdtree":
            cf_explainer.certification_limit = global_perf.get("certification_limit")
        explainers["cfmaps"] = cf_explainer
    if "lire" in methods_to_run:
        refresh_build_metrics = not resume_existing or method_build_needs_retry(
            results[0], "lire"
        )
        lire_explainer, lire_metrics = build_lire_explainer(
            rf,
            dataset_context.X_train,
            dataset_context.feature_types,
            dataset_context.train_feature_possible_values,
            onehot_groups=dataset_context.onehot_groups,
        )
        update_build_metrics(results[0], lire_metrics, force=refresh_build_metrics)
        explainers["lire"] = lire_explainer
    if "dice" in methods_to_run:
        refresh_build_metrics = not resume_existing or method_build_needs_retry(
            results[0], "dice"
        )
        dice_explainer, dice_metrics = build_dice_explainer(
            rf,
            dataset_context,
            method=config.dice_method,
        )
        update_build_metrics(results[0], dice_metrics, force=refresh_build_metrics)
        explainers["dice"] = dice_explainer

    try:
        rows_total = len(samples)
        for row_idx, x in enumerate(samples, start=1):
            current_label = int(sample_labels[row_idx - 1])
            target_label = choose_target_label(
                classes, current_label=current_label, seed=spec.seed
            )
            row_seed = spec.seed + row_idx - 1
            row = results[row_idx]
            if "query" in row:
                existing_query = np.asarray(row["query"], dtype=np.float64)
                if not np.allclose(existing_query, x):
                    raise ValueError(
                        f"{json_path.name} row {row_idx} query does not match the deterministic sample set."
                    )
            if use_saved_queries:
                target_label = int(row["target_label"])
            row["query"] = x.tolist()
            row["query_label"] = current_label
            row["target_label"] = target_label

            if "eece" in methods_to_run and row_needs_method_resume(row, "eece"):
                # Reuse a completed raw EECE attempt when resuming old results.
                if row.get("eece_explain_time") is None:
                    explainer = explainers.get("eece")
                    result = (
                        unavailable_result(
                            "eece",
                            results[0].get("eece_build_error") or "EECE build failed",
                        )
                        if explainer is None
                        else explain_with_eece(
                            explainer,
                            x,
                            target_label,
                            rf,
                            dataset_context,
                            config.method_timeout_seconds,
                        )
                    )
                    row.update(result)
                if not row.get("eece_valid"):
                    if (
                        row.get("lire_explain_time") is None
                        or results[0].get("lire_build_time") is None
                    ):
                        if "lire" not in explainers:
                            lire, metrics = build_lire_explainer(
                                rf,
                                dataset_context.X_train,
                                dataset_context.feature_types,
                                dataset_context.train_feature_possible_values,
                                onehot_groups=dataset_context.onehot_groups,
                            )
                            explainers["lire"] = lire
                            update_build_metrics(
                                results[0],
                                metrics,
                                force=method_build_needs_retry(results[0], "lire"),
                            )
                        if row.get("lire_explain_time") is None:
                            lire = explainers["lire"]
                            if lire is None:
                                raise RuntimeError(
                                    results[0].get("lire_build_error")
                                    or "LiRE fallback build failed"
                                )
                            row.update(
                                explain_with_lire(
                                    lire,
                                    x,
                                    target_label,
                                    rf,
                                    onehot_groups=dataset_context.onehot_groups,
                                    method_timeout_seconds=config.method_timeout_seconds,
                                )
                            )
                    apply_eece_lire_fallback(row)
                    update_eece_fallback_build_time(results[0])
                log_method_progress(row_idx, rows_total, "eece", row, config)

            if "mip" in methods_to_run and row_needs_method_resume(row, "mip"):
                mip_explainer = explainers.get("mip")
                result = (
                    unavailable_result(
                        "mip", results[0].get("mip_build_error") or "MIP build failed."
                    )
                    if mip_explainer is None
                    else explain_with_mip(
                        mip_explainer,
                        x,
                        target_label,
                        rf,
                        onehot_groups=dataset_context.onehot_groups,
                        method_timeout_seconds=config.method_timeout_seconds,
                    )
                )
                row.update(result)
                log_method_progress(row_idx, rows_total, "mip", result, config)

            if "cfmaps" in methods_to_run and row_needs_method_resume(row, "cfmaps"):
                cf_explainer = explainers.get("cfmaps")
                result = (
                    unavailable_result(
                        "cfmaps",
                        results[0].get("cfmaps_build_error") or "CFMaps build failed.",
                    )
                    if cf_explainer is None
                    else explain_with_cfmaps(
                        cf_explainer,
                        x,
                        target_label,
                        rf,
                        onehot_groups=dataset_context.onehot_groups,
                        method_timeout_seconds=config.method_timeout_seconds,
                    )
                )
                row.update(result)
                log_method_progress(row_idx, rows_total, "cfmaps", result, config)

            if "ftweak" in methods_to_run and row_needs_method_resume(row, "ftweak"):
                result = explain_with_ftweak(
                    rf,
                    x,
                    target_label,
                    feature_types=dataset_context.feature_types,
                    onehot_groups=dataset_context.onehot_groups,
                    method_timeout_seconds=config.method_timeout_seconds,
                )
                row.update(result)
                log_method_progress(row_idx, rows_total, "ftweak", result, config)

            if "lire" in methods_to_run and row_needs_method_resume(row, "lire"):
                lire_explainer = explainers.get("lire")
                result = (
                    unavailable_result(
                        "lire",
                        results[0].get("lire_build_error") or "LiRE build failed.",
                    )
                    if lire_explainer is None
                    else explain_with_lire(
                        lire_explainer,
                        x,
                        target_label,
                        rf,
                        onehot_groups=dataset_context.onehot_groups,
                        method_timeout_seconds=config.method_timeout_seconds,
                    )
                )
                row.update(result)
                log_method_progress(row_idx, rows_total, "lire", result, config)

            if "dice" in methods_to_run and row_needs_method_resume(row, "dice"):
                dice_explainer = explainers.get("dice")
                result = (
                    unavailable_result(
                        "dice",
                        results[0].get("dice_build_error") or "DiCE build failed.",
                        target_label=target_label,
                    )
                    if dice_explainer is None
                    else explain_with_dice(
                        dice_explainer,
                        x,
                        target_label,
                        dataset_context,
                        rf,
                        config,
                        seed=row_seed,
                    )
                )
                row.update(result)
                log_method_progress(row_idx, rows_total, "dice", result, config)

            if row_idx % 10 == 0:
                write_results(json_path, results)
    finally:
        write_results(json_path, results)
    print(f"\t[CF-Maps] seed={spec.seed} results saved to {json_path}")


def main(
    experiment_number: int,
    learner: str,
    overwrite: bool = True,
    resume: bool = False,
    config: BenchmarkConfig | None = None,
    seed: int | None = None,
) -> None:
    benchmark_config = config or BenchmarkConfig(learner=learner)
    selected_seeds = [seed] if seed is not None else list(seeds)
    base_spec = experiment_config_from_number(
        experiment_number,
        seed=selected_seeds[0],
        one_based=True,
    )
    per_seed_runtime, full_experiment_runtime = estimate_max_runtime(
        benchmark_config, n_seeds=len(selected_seeds)
    )
    print(
        f"[CF-Maps] experiment={experiment_number} dataset={base_spec.dataset_name} "
        f"est={base_spec.n_estimators} depth={base_spec.max_depth} "
        f"learner={benchmark_config.learner}"
    )
    print(
        f"[CF-Maps] selected methods={','.join(benchmark_config.methods)} "
        f"generation_timeout={benchmark_config.method_timeout_seconds}s "
        f"max_runtime_per_seed={format_duration(per_seed_runtime)} "
        f"max_runtime_all_seeds={format_duration(full_experiment_runtime)}"
    )

    for selected_seed in selected_seeds:
        spec = experiment_config_from_number(
            experiment_number,
            seed=selected_seed,
            one_based=True,
        )
        print(
            f"\t[CF-Maps] Running dataset={spec.dataset_name}, "
            f"n_estimators={spec.n_estimators}, max_depth={spec.max_depth}, "
            f"seed={spec.seed}, resource_id={spec.resource_tag}..."
        )
        performances_exist = check_exists(
            spec.dataset_name,
            spec.n_estimators,
            spec.max_depth,
            spec.seed,
            file="performances",
        )
        if performances_exist and not overwrite and not resume:
            print("\t PASSING THIS EXPERIMENT (ALREADY EXISTS)!")
            continue
        if not check_exists(
            spec.dataset_name,
            spec.n_estimators,
            spec.max_depth,
            spec.seed,
            file="experiment",
        ):
            raise FileNotFoundError(
                f"Run experiments.BAExperiments --experiment {experiment_number} "
                f"--seed {selected_seed} before benchmarking."
            )
        run_seed(spec, benchmark_config, resume=resume and performances_exist)

    print("[CF-Maps] Done.")


def resume_saved_run(
    path: Path, config: BenchmarkConfig, *, force_eece: bool = False
) -> None:
    """Add selected methods to a saved benchmark without regenerating queries."""
    import fcntl

    if force_eece and config.methods != ("eece",):
        raise ValueError("--force-eece requires --methods eece")
    match = PERFORMANCE_FILE_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Not a benchmark result filename: {path.name}")
    spec = ExperimentSpec(
        match["dataset"],
        int(match["n_estimators"]),
        int(match["max_depth"]),
        int(match["seed"]),
    )
    with path.with_suffix(".resume.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = json.loads(path.read_text())
        if len(results) < 2:
            raise ValueError(f"No saved queries in {path}")
        if not force_eece and all(
            not method_needs_resume(results, method) for method in config.methods
        ):
            print(f"Already complete: {path.name}")
            return
        config = replace(
            config,
            method_timeout_seconds=results[0].get(
                "method_timeout_seconds", config.method_timeout_seconds
            ),
        )
        run_seed(
            spec,
            config,
            resume=True,
            json_path=path,
            use_saved_queries=True,
            force_eece=force_eece,
        )


if __name__ == "__main__":
    args = build_parser().parse_args()
    config = build_config(args)
    if args.force_eece and (args.resume_from is None or config.methods != ("eece",)):
        raise ValueError("--force-eece requires --resume-from and --methods eece")
    if config.method_timeout_seconds <= 0:
        raise ValueError("--method-timeout must be strictly positive.")
    if config.log_every <= 0:
        raise ValueError("--log-every must be strictly positive.")
    if config.dice_total_cfs <= 0:
        raise ValueError("--dice-total-cfs must be strictly positive.")
    if config.dice_maxiterations <= 0:
        raise ValueError("--dice-maxiterations must be strictly positive.")
    if args.seed is not None and args.seed not in seeds:
        raise ValueError(f"--seed must be one of: {', '.join(map(str, seeds))}.")
    ensure_dir(RESULTS_DIR)
    if args.resume_from is not None:
        import signal

        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminate)
        resume_saved_run(args.resume_from, config, force_eece=args.force_eece)
    else:
        main(
            args.experiment,
            learner=args.learner,
            overwrite=not args.no_overwrite,
            resume=args.resume,
            config=config,
            seed=args.seed,
        )
