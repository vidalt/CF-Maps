if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cfmaps.utils._BAWrapper import BATreesAPI, certification_budget
from experiments.helpers import (
    ba_resource_tag,
    experiment_config_from_number,
    experiment_number_from_config,
    experiment_result_filename,
    get_rf_model_path,
    load_source_dataset_split,
    round_rf_thresholds,
)
from experiments.parameters import (
    BA_TREES_DIR,
    EXPERIMENT_FORESTS_DIR,
    RESULTS_DIR,
    SEEDS,
    TOTAL_BASE_EXPERIMENTS,
    encoded_features,
)


def extract_batrees_rf(
    experiment_number: int,
    rf: RandomForestClassifier,
    columns_names: list[str],
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    y_train: np.ndarray[Any, np.dtype[np.int64]],
    X_test: np.ndarray[Any, np.dtype[np.float64]],
    y_test: np.ndarray[Any, np.dtype[np.int64]],
    dataset_name: str,
    feature_types: list[str],  # type: ignore
    objective: int = 7,
    seed: int = 1,
    resource_id: str | None = None,
    certification_limit: int | None = None,
) -> float:
    """
    Extract a BATrees representation of the given RandomForestClassifier.
    """
    api = BATreesAPI(
        repo_dir=BA_TREES_DIR,
        auto_build=True,
        experiment_number=experiment_number,
        resource_id=resource_id,
        objective=objective,
        overwrite=True,
    )
    start_time = time.time()
    ba_tree = api.convert(
        rf=rf,
        columns_names=columns_names,
        X_train=X_train,
        y_train=y_train,  # type: ignore
        X_test=X_test,
        y_test=y_test,  # type: ignore
        dataset_name=dataset_name,
        feature_types=feature_types,
        objective=objective,
        seed=seed,
        certification_limit=certification_limit,
        max_trees=rf.n_estimators,  # type: ignore
        encoded_features=encoded_features[dataset_name]
        if dataset_name in encoded_features
        else None,
    )
    extraction_time = time.time() - start_time
    # Unresolved leaves carry provisional labels only. Verify every certified
    # prediction, including all points when the extraction is complete.
    for split, X in (("training", X_train), ("test", X_test)):
        predictions = rf.predict(X)
        checked = 0
        for index, (row, expected) in enumerate(zip(X, predictions, strict=True)):
            leaf = ba_tree.leaf_at(row)
            if not leaf.certified:
                if objective == 6:
                    raise RuntimeError("Complete extraction returned an unresolved leaf.")
                continue
            if leaf.pred_class != expected:
                raise RuntimeError(f"Certified prediction mismatch on {split} row {index}.")
            checked += 1
        print(f"Verified {checked}/{len(X)} certified {split} predictions.")
    return extraction_time


def run_experiment(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
    experiment_number: int,
    objective: int = 7,
    certification_limit: int | None = None,
) -> None:
    """
    Run the BATrees extraction experiment on the specified dataset.
    """
    certification_limit = certification_budget(objective, certification_limit)
    metrics = {"objective": objective, "certification_limit": certification_limit}
    (
        (X_train, X_test, y_train, y_test),
        feature_types,
        columns_names,
    ) = load_source_dataset_split(dataset_name, seed=seed)

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
    )
    rf.fit(X_train, y_train)
    rf = round_rf_thresholds(
        rf,
        feature_types=feature_types,
        encoded_features_str=encoded_features.get(dataset_name),
    )

    EXPERIMENT_FORESTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = get_rf_model_path(dataset_name, n_estimators, max_depth, seed)
    joblib.dump(rf, model_path)
    resource_id = ba_resource_tag(
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    metrics["dataset_name"] = dataset_name
    metrics["n_estimators"] = n_estimators
    metrics["max_depth"] = max_depth
    metrics["seed"] = seed
    metrics["experiment_number"] = experiment_number
    metrics["resource_id"] = resource_id
    metrics["rf_model_path"] = str(model_path)
    metrics["rf_train_accuracy"] = rf.score(X_train, y_train)
    metrics["rf_test_accuracy"] = rf.score(X_test, y_test)

    extraction_time = extract_batrees_rf(
        experiment_number=experiment_number,
        rf=rf,
        columns_names=columns_names,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        dataset_name=dataset_name,
        feature_types=feature_types,
        seed=seed,
        objective=objective,
        certification_limit=certification_limit,
        resource_id=resource_id,
    )
    metrics["extraction_time"] = extraction_time
    filename = experiment_result_filename(dataset_name, n_estimators, max_depth, seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / filename
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Experiment results saved to {result_path}")


def run_all_experiments(
    experiment_number: int = 1,
    objective: int = 7,
    seed: int | None = None,
    certification_limit: int | None = None,
) -> None:
    """
    Run the preprocessing experiment for one dataset/RF/depth configuration.
    """
    selected_seeds = [seed] if seed is not None else list(SEEDS)
    for selected_seed in selected_seeds:
        spec = experiment_config_from_number(
            experiment_number,
            seed=selected_seed,
            one_based=True,
        )
        full_experiment_number = experiment_number_from_config(
            dataset_name=spec.dataset_name,
            n_estimators=spec.n_estimators,
            max_depth=spec.max_depth,
            seed=spec.seed,
            one_based=True,
        )
        print(
            f"Running experiment={experiment_number} "
            f"full_experiment={full_experiment_number} "
            f"dataset={spec.dataset_name} "
            f"n_estimators={spec.n_estimators} "
            f"max_depth={spec.max_depth} seed={spec.seed} "
            f"resource_id={spec.resource_tag}"
        )
        run_experiment(
            spec.dataset_name,
            spec.n_estimators,
            spec.max_depth,
            spec.seed,
            experiment_number=full_experiment_number,
            objective=objective,
            certification_limit=certification_limit,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run BATrees extraction experiments.")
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
    parser.add_argument("--obj", type=int, choices=(6, 7), default=7,
                        help="7 for budgeted extraction (default), 6 for complete.")
    parser.add_argument("--certification-limit", type=int,
                        help="Certified region budget for --obj 7 (default 1000000).")
    args = parser.parse_args()
    try:
        limit = certification_budget(args.obj, args.certification_limit)
    except ValueError as exc:
        parser.error(str(exc))
    run_all_experiments(
        experiment_number=args.experiment,
        objective=args.obj,
        certification_limit=limit,
        seed=args.seed,
    )
