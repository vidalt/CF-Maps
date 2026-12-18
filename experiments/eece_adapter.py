from __future__ import annotations

import importlib.util
import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from experiments.parameters import EECE_SOURCE


def _load_upstream_class() -> type[Any]:
    if not EECE_SOURCE.exists():
        raise FileNotFoundError(
            f"Missing upstream EECE checkout: {EECE_SOURCE}. "
            "Clone https://github.com/Haifei-ZHANG/EECE there."
        )
    spec = importlib.util.spec_from_file_location(
        "upstream_eece_generators", EECE_SOURCE
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load upstream EECE module from {EECE_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CFGenerators


def build_eece(
    rf: RandomForestClassifier,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_names: list[str],
    feature_types: list[str],
) -> tuple[Any | None, dict[str, Any]]:
    """Construct EECE using the upstream implementation without modifying it."""
    start = time.perf_counter()
    try:
        generator_class = _load_upstream_class()
        upstream_types = [
            "int" if str(feature_type).upper() in {"B", "D", "E"} else "float"
            for feature_type in feature_types
        ]
        feature_constraints = {
            "immutable": None,
            "increasing": None,
            "decreasing": None,
            "data types": upstream_types,
        }
        explainer = generator_class(
            rf,
            np.asarray(X_train, dtype=np.float64),
            [str(name) for name in feature_names],
            feature_constraints,
            dist_type="L1",
        )
        explainer.fit()
        return explainer, {
            "eece_build_seconds": time.perf_counter() - start,
            "eece_build_error": None,
            "eece_upstream_commit": "d790dd78589695fd0cb8bf5707106aa9fb2dd613",
            "eece_source": str(EECE_SOURCE),
            "eece_internal_distance": "MAD-normalized L1 (upstream)",
            "eece_reported_distance": "experiment l1_cost",
        }
    except Exception as exc:
        return None, {
            "eece_build_seconds": time.perf_counter() - start,
            "eece_build_error": f"{type(exc).__name__}: {exc}",
            "eece_upstream_commit": "d790dd78589695fd0cb8bf5707106aa9fb2dd613",
            "eece_source": str(EECE_SOURCE),
            "eece_internal_distance": "MAD-normalized L1 (upstream)",
            "eece_reported_distance": "experiment l1_cost",
        }


def is_feasible_eece_cf(
    x_cf: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[str],
    feature_possible_values: list[list[float]],
    onehot_groups: list[list[int]],
    feature_min: np.ndarray[Any, np.dtype[np.float64]],
    feature_max: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[bool, str]:
    if x_cf.ndim != 1 or len(x_cf) != len(feature_types):
        return False, "unexpected counterfactual shape"
    if not bool(np.all(np.isfinite(x_cf))):
        return False, "non-finite counterfactual"
    tolerance = 1e-8
    if bool(np.any(x_cf < feature_min - tolerance)) or bool(
        np.any(x_cf > feature_max + tolerance)
    ):
        return False, "outside dataset bounds"
    for feature, feature_type in enumerate(feature_types):
        if str(feature_type).upper() not in {"B", "D", "E"}:
            continue
        possible = np.asarray(feature_possible_values[feature], dtype=np.float64)
        if len(possible) and not bool(
            np.any(np.isclose(possible, x_cf[feature], atol=tolerance, rtol=0.0))
        ):
            return False, f"invalid discrete value at feature {feature}"
    for group in onehot_groups:
        values = x_cf[group]
        if not np.isclose(np.sum(values), 1.0, atol=tolerance, rtol=0.0) or not bool(
            np.all(
                np.isclose(values, 0.0, atol=tolerance, rtol=0.0)
                | np.isclose(values, 1.0, atol=tolerance, rtol=0.0)
            )
        ):
            return False, f"invalid one-hot group {group}"
    return True, ""


def query_eece(
    explainer: Any,
    x: np.ndarray[Any, np.dtype[np.float64]],
    target_label: int,
    rf: RandomForestClassifier,
    feature_types: list[str],
    feature_possible_values: list[list[float]],
    onehot_groups: list[list[int]],
    feature_min: np.ndarray[Any, np.dtype[np.float64]],
    feature_max: np.ndarray[Any, np.dtype[np.float64]],
    cost_function: Any,
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        upstream_result = explainer.generate_cf(
            np.asarray(x, dtype=np.float64),
            target_label,
            generator="eece",
            dist_type="L1",
        )
        elapsed = time.perf_counter() - start
        if upstream_result.get("cf") is None:
            return {
                "eece_valid": False,
                "eece_rf_valid": False,
                "eece_feasible": False,
                "eece_distance": float("inf"),
                "eece_time_seconds": elapsed,
                "eece_counterfactual": None,
                "eece_error": "upstream EECE returned no counterfactual",
            }
        x_cf = np.asarray(upstream_result["cf"], dtype=np.float64).reshape(-1)
        rf_valid = bool(int(rf.predict(x_cf.reshape(1, -1))[0]) == target_label)
        feasible, feasibility_error = is_feasible_eece_cf(
            x_cf,
            feature_types,
            feature_possible_values,
            onehot_groups,
            feature_min,
            feature_max,
        )
        valid = rf_valid and feasible
        return {
            "eece_valid": valid,
            "eece_rf_valid": rf_valid,
            "eece_feasible": feasible,
            "eece_distance": cost_function(x, x_cf, onehot_groups),
            "eece_time_seconds": elapsed,
            "eece_counterfactual": x_cf.tolist(),
            "eece_error": "" if valid else feasibility_error or "RF target mismatch",
        }
    except Exception as exc:
        return {
            "eece_valid": False,
            "eece_rf_valid": False,
            "eece_feasible": False,
            "eece_distance": float("inf"),
            "eece_time_seconds": time.perf_counter() - start,
            "eece_counterfactual": None,
            "eece_error": f"{type(exc).__name__}: {exc}",
        }
