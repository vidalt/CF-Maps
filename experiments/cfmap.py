from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import json
import time
from pathlib import Path
from typing import Any, Literal, Union

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cfmaps import CFMapsGenerator
from cfmaps.utils._rectangles import HRectangle
from experiments.helpers import (
    experiment_config_from_number,
    generate_samples_in_rectangle,
    get_ba_tree_path,
    get_feature_bounds_from_dataset,
    get_feature_data,
    get_hyper_rectangles_from_ba_tree,
    get_rf_model_path,
    get_samples,
    load_dataset,
    parse_ba_tree_file,
    parse_onehot_groups,
)
from experiments.parameters import (
    BA_DATASETS_DIR,
    DEFAULT_MAX_DEPTH,
    DEFAULT_N_ESTIMATORS,
    K_CF,
    MULTINORMS_DIR,
    NORMS,
    boxplot_datasets,
    encoded_features,
)
from experiments.parameters import SEEDS as seeds


def validate_rectangle(
    rect: HRectangle,
    rf: RandomForestClassifier,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
) -> bool:
    """Check observed points without inventing invalid categorical combinations."""
    samples = generate_samples_in_rectangle(10, rect.lb, rect.ub, X_train)
    return len(samples) == 0 or bool(np.all(rf.predict(samples) == rect.class_label))


def build_cfmaps_once(
    n_estimators: int,
    max_depth: int,
    dataset_name: str,
    seed: int,
    X_train: np.ndarray[Any, np.dtype[np.float64]],
    feature_types: list[Literal["F", "D", "E", "B"]],
    feature_possible_values: list[list[float]] | None,
    learner: str,
    rf: RandomForestClassifier,
) -> tuple[CFMapsGenerator, dict[str, Any]]:
    tree_path = get_ba_tree_path(
        dataset_name=dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )

    ba_tree = parse_ba_tree_file(tree_path)
    fmin, fmax = get_feature_bounds_from_dataset(X_train)
    rectangles = get_hyper_rectangles_from_ba_tree(ba_tree, fmin, fmax)

    for rect_list in rectangles:
        for rect in rect_list:
            if not validate_rectangle(rect, rf, X_train):
                print(f"Warning: CF-Maps Rectangle {rect.name} failed validation.")

    bounds = [(float(fmin[i]), float(fmax[i])) for i in range(X_train.shape[1])]

    t0 = time.time()
    cf = CFMapsGenerator(
        rectangles=rectangles,
        norm=1,  # initial
        bounds=bounds,
        feature_types=feature_types,
        feature_possible_values=feature_possible_values,
        data=X_train,
        onehot_groups=parse_onehot_groups(encoded_features.get(dataset_name)),
    )
    build_time = time.time() - t0

    # train initial
    t1 = time.time()
    if learner == "kdtree":
        cf.train_kdtree()
    elif learner == "bf":
        cf.train_brute_force()
    else:
        raise ValueError(f"Unsupported learner: {learner}")
    train_time = time.time() - t1

    return cf, {
        "cfmaps_build_time": build_time,
        "cfmaps_train_time_norm1": train_time,
        "cfmaps_n_regions": int(sum(len(r) for r in cf.rectangles)),  # type: ignore
    }


def retrain_for_norm(
    cf: CFMapsGenerator, learner: str, new_norm: Union[int, Literal["inf"]]
) -> float:
    cf.norm = new_norm
    t0 = time.time()
    if learner == "kdtree":
        cf.train_kdtree()
    elif learner == "bf":
        cf.train_brute_force()
    else:
        raise ValueError(f"Unsupported learner: {learner}")
    return time.time() - t0


def pick_k_points_from_data(
    data: np.ndarray[Any, np.dtype[np.float64]],
    k: int,
    seed: int,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    return get_samples(data, n_samples=k, random_state=seed)


def time_generate_k_cfs(
    cf: CFMapsGenerator,
    rf: RandomForestClassifier,
    X_points: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[float, list[float]]:
    times: list[float] = []
    cum = 0.0
    n_classes = len(rf.classes_)  # type: ignore
    for x in X_points:
        aim_label = (int(rf.predict(x.reshape(1, -1))[0]) + 1) % n_classes
        t0 = time.time()
        _ = cf.explain(x, desired_class=aim_label)  # type: ignore
        dt = time.time() - t0
        times.append(dt)
        cum += dt
    return cum, times


def norm_to_tag(n: Union[int, Literal["inf"]]) -> str:
    return str(n)


def run_seed_multinorm(
    dataset_name: str,
    n_estimators: int,
    max_depth: int,
    seed: int,
    learner: str,
    out_dir: Path,
    overwrite: bool = True,
    queries: int = K_CF,
) -> None:
    rf_path = get_rf_model_path(dataset_name, n_estimators, max_depth, seed)
    ds_dir = out_dir / dataset_name
    out_path = ds_dir / (
        f"multinorm_{dataset_name}_estimators{n_estimators}_depth{max_depth}_seed{seed}_learner{learner}.json"
    )
    if out_path.exists() and not overwrite:
        print(f"\t[CF-Maps multinorm] Output already exists at {out_path}, skipping.")
        return

    if not rf_path.exists():
        raise FileNotFoundError(
            f"RF model not found at {rf_path}. Run experiments.BAExperiments "
            "for this forest configuration first."
        )
    rf = joblib.load(rf_path)

    X_train, _, X_test, _ = load_dataset(
        dataset_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    typed_path = str(BA_DATASETS_DIR / dataset_name / f"{dataset_name}.csv")
    ftypes, fpv = get_feature_data(X_train, typed_path)

    cf, global_info = build_cfmaps_once(
        n_estimators, max_depth, dataset_name, seed, X_train, ftypes, fpv, learner, rf
    )

    X_points = pick_k_points_from_data(X_test, queries, seed=seed)

    ds_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "dataset": dataset_name,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "seed": seed,
        "learner": learner,
        "k_cfs": int(X_points.shape[0]),
        "x_source": "X_test",
        **global_info,
        "results_by_norm": {},
    }

    for new_norm in NORMS:
        retrain_time = retrain_for_norm(cf, learner, new_norm)
        cumulative_time, per_times = time_generate_k_cfs(cf, rf, X_points)

        payload["results_by_norm"][norm_to_tag(new_norm)] = {
            "retrain_time": retrain_time,
            "cumulative_time": cumulative_time,
            "times": per_times,
        }

        print(
            f"\t[CF-Maps multinorm] seed={seed} norm={new_norm} "
            f"retrain={retrain_time:.4f}s total={cumulative_time:.4f}s"
        )

    out_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    print(f"\t[CF-Maps multinorm] wrote {out_path}")


def main(experiment_number: int, learner: str, out_dir: str, queries: int = K_CF) -> None:
    spec = experiment_config_from_number(
        experiment_number,
        seed=seeds[0],
        one_based=True,
    )
    dataset_name = spec.dataset_name
    if dataset_name not in boxplot_datasets:
        print(f"\t Skipping : dataset {dataset_name} not in boxplot_datasets.")
        return
    n_estimators: int = DEFAULT_N_ESTIMATORS
    max_depth: int = DEFAULT_MAX_DEPTH

    print(
        f"[CF-Maps multinorm] experiment={experiment_number} dataset={dataset_name} "
        f"est={n_estimators} depth={max_depth} learner={learner}"
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        run_seed_multinorm(
            dataset_name, n_estimators, max_depth, seed, learner, out_path, queries=queries
        )

    print("[CF-Maps multinorm] Done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, default=1)
    parser.add_argument(
        "--learner", type=str, default="kdtree", choices=["kdtree", "bf"]
    )
    parser.add_argument("--out_dir", type=str, default=str(MULTINORMS_DIR))
    parser.add_argument(
        "--legacy-queries", action="store_true", help="Use 50 test queries per seed."
    )
    args = parser.parse_args()
    assert args.experiment in range(1, len(boxplot_datasets) + 1), (
        f"Experiment number must be between 1 and {len(boxplot_datasets)}."
    )

    main(args.experiment, args.learner, args.out_dir, 50 if args.legacy_queries else K_CF)
