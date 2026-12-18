from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from cfmaps.utils._rectangles import HRectangle

DEFAULT_CERTIFICATION_LIMIT = 1_000_000


def certification_budget(objective: int, limit: int | None) -> int | None:
    """Resolve the budget once for the native command and run metadata."""
    if objective != 7:
        if limit is not None:
            raise ValueError("certification_limit is only valid for objective 7.")
        return None
    if limit is None:
        return DEFAULT_CERTIFICATION_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit <= 0:
        raise ValueError("certification_limit must be a positive integer.")
    return int(limit)


HEURISTIC_POLICY_ALIASES = {
    "frequency": "frequency",
    "forest_frequency": "frequency",
    "most_frequent": "frequency",
    "1": "frequency",
    "leaf_balance": "leaf_balance",
    "reachable_leaf_balance": "leaf_balance",
    "balance": "leaf_balance",
    "2": "leaf_balance",
}


def normalize_heuristic_policy(policy: Optional[str]) -> str:
    if policy is None or str(policy).strip() == "":
        return "frequency"
    normalized = HEURISTIC_POLICY_ALIASES.get(str(policy).strip().lower())
    if normalized is None:
        choices = ", ".join(sorted({"frequency", "leaf_balance"}))
        raise ValueError(
            f"Unknown heuristic policy {policy!r}. Expected one of: {choices}."
        )
    return normalized


class BATreesRunTimeout(TimeoutError):
    def __init__(
        self,
        timeout_seconds: float,
        stdout: str,
        cmd: List[str],
        tree_path: Path,
        out_path: Path,
    ) -> None:
        super().__init__(f"bornAgain timed out after {timeout_seconds:.1f}s")
        self.timeout_seconds = float(timeout_seconds)
        self.stdout = stdout
        self.cmd = cmd
        self.tree_path = tree_path
        self.out_path = out_path


# ----------------------------
# Born-Again Tree representation
# ----------------------------


@dataclass(frozen=True)
class BANode:
    node_id: int
    kind: str  # "IN" or "LN"
    left: int
    right: int
    feature: int
    threshold: float
    depth: int
    pred_class: int  # for leaves; -1 for internal
    certified: bool = (
        True  # obj=7 leaves may be uncertified; old trees default to certified
    )


class BornAgainTree:
    def __init__(
        self,
        nodes: Dict[int, BANode],
        n_features: int,
        n_classes: int,
        root_id: int = 0,
    ) -> None:
        self.nodes = nodes
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.root_id = int(root_id)

    def leaf_at(self, x: np.ndarray[Any, np.dtype[np.float64]]) -> BANode:
        nid = self.root_id
        while True:
            node = self.nodes[nid]
            if node.kind == "LN":
                return node
            nid = node.left if x[node.feature] <= node.threshold else node.right

    def predict(
        self, X: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]]
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        Xn = np.asarray(X, dtype=float)
        if Xn.ndim == 1:
            Xn = Xn.reshape(1, -1)
        if Xn.shape[1] != self.n_features:
            raise ValueError(
                f"X has {Xn.shape[1]} features, expected {self.n_features}."
            )
        return np.array([self.leaf_at(row).pred_class for row in Xn], dtype=int)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "root_id": self.root_id,
            "nodes": {k: vars(v) for k, v in self.nodes.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def decision_path(
        self, X: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]]
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        Xn = np.asarray(X, dtype=float)
        if Xn.ndim == 1:
            Xn = Xn.reshape(1, -1)
        if Xn.shape[1] != self.n_features:
            raise ValueError(
                f"X has {Xn.shape[1]} features, expected {self.n_features}."
            )
        paths = []
        for row in Xn:
            path = []
            nid = self.root_id
            while True:
                node = self.nodes[nid]
                path.append(nid)
                if node.kind == "LN":
                    break
                nid = node.left if row[node.feature] <= node.threshold else node.right
            paths.append(path)
        return np.array(paths, dtype=int)


# ----------------------------
# BA-Trees API wrapper
# ----------------------------


class BATreesAPI:
    """
    Writes the forest and split files under src/resources/,
    then runs bornAgain and returns a parsed decision tree.
    """

    def __init__(
        self,
        repo_dir: Union[str, Path],
        experiment_number: int,
        resource_id: Optional[str] = None,
        objective: int = 7,
        executable: Optional[Union[str, Path]] = None,
        auto_build: bool = True,
        overwrite: bool = False,
        include_objective_in_output_name: bool = False,
        policy: str = "frequency",
        max_memory_gb: Optional[float] = 64.0,
        resources_dir: Path | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).expanduser().resolve()
        if not self.repo_dir.exists():
            raise FileNotFoundError(f"repo_dir does not exist: {self.repo_dir}")

        self.dp_dir = self.repo_dir / "src" / "born_again_dp"
        self._exe_suffix = ".exe" if os.name == "nt" else ""
        self.objective = int(objective)
        self._explicit_executable = executable is not None
        default_exe = self._binary_path(self.objective)
        self.executable = (
            Path(executable).expanduser().resolve() if executable else default_exe
        )

        # resources only
        self.resources_dir = resources_dir or self.repo_dir / "src" / "resources"
        self.datasets_dir = self.resources_dir / "datasets"
        self.forests_dir = self.resources_dir / "forests"

        # NEW
        self.experiment_number = experiment_number
        self.resource_id = resource_id
        self.overwrite = overwrite
        self.auto_build = auto_build
        self.include_objective_in_output_name = include_objective_in_output_name
        self.policy = normalize_heuristic_policy(policy)
        self.max_memory_gb = max_memory_gb
        self._rebuilt_for_sampled_cells = False
        self._ensure_executable()

    def _binary_name(self, objective: int) -> str:
        return f"bornAgain{objective}{self._exe_suffix}"

    def _binary_path(self, objective: int) -> Path:
        return self.dp_dir / self._binary_name(objective)

    def _ensure_executable(self) -> Path:
        needs_build = not self.executable.exists()
        if self.auto_build and needs_build:
            self.build()

        if not self.executable.exists():
            raise FileNotFoundError(
                "BA-Trees executable not found.\n"
                f"Expected objective-specific binary: {self.executable}\n"
                f"Build it with `make -B BIN_NAME={self.executable.name}`."
            )

        return self.executable

    def build(self) -> None:
        make = shutil.which("make")
        if make is None:
            raise RuntimeError(
                "`make` not found on PATH. Build the BA-Trees executable manually, or install make."
            )
        if self._explicit_executable and self.executable.parent != self.dp_dir:
            raise RuntimeError(
                "auto_build only supports executables inside the BA-Trees build directory. "
                f"Requested explicit executable: {self.executable}"
            )
        target_binary_name = self.executable.name
        cmd = [make, "-B", f"BIN_NAME={target_binary_name}"]
        proc = subprocess.run(
            cmd,
            cwd=str(self.dp_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"BA-Trees build failed (exit {proc.returncode}). Output:\n{proc.stdout}"
            )

        expected_executable = self.dp_dir / target_binary_name
        if not expected_executable.exists():
            raise RuntimeError(
                "Build succeeded but executable was not found at the expected path:\n"
                f"  {expected_executable}\n"
                "Pass executable=... when constructing BATreesAPI if your binary is elsewhere."
            )

    def get_output_prefix_name(
        self,
        dataset_name: str,
        experiment_index: int,
        objective: Optional[int] = None,
        resource_id: Optional[str] = None,
    ) -> str:
        objective_used = self.objective if objective is None else int(objective)
        identifier = resource_id or self.resource_id or str(experiment_index)
        legacy_numeric_identifier = identifier.isdigit()
        if self.include_objective_in_output_name:
            if legacy_numeric_identifier:
                return f"{dataset_name}.BA_obj{objective_used}_{identifier}"
            return f"{dataset_name}.obj{objective_used}_{identifier}"
        if legacy_numeric_identifier:
            return f"{dataset_name}.BA{identifier}"
        return f"{dataset_name}.{identifier}"

    # -------- RF -> txt (BA-Trees input forest format) --------

    @staticmethod
    def rf_to_batrees_txt(
        rf: RandomForestClassifier,
        dataset_name: str,
        fold_index: Union[int, str],
    ) -> str:
        """
        Export sklearn RandomForestClassifier into BA-Trees forest text format.
        (Same style as the Issue #4 helper function used by BA-Trees users.)
        """
        if not hasattr(rf, "estimators_"):
            raise ValueError(
                "rf must be a fitted sklearn RandomForestClassifier (missing estimators_)."
            )

        forest = rf.estimators_
        if len(forest) == 0:
            raise ValueError("Random forest has no estimators.")

        tree0 = forest[0].tree_
        nb_trees = len(forest)
        nb_features = int(tree0.n_features)
        nb_classes = int(getattr(rf, "n_classes_", None) or tree0.value.shape[-1])  # type: ignore
        max_depth = max(int(est.tree_.max_depth) for est in forest)  # type: ignore

        out: List[str] = []
        out.append(
            f"DATASET_NAME: {dataset_name}.train{fold_index}.csv"
            f"\nENSEMBLE: RF"
            f"\nNB_TREES: {nb_trees}"
            f"\nNB_FEATURES: {nb_features}"
            f"\nNB_CLASSES: {nb_classes}"
            f"\nMAX_TREE_DEPTH: {max_depth}"
            "\nFormat: node / node type (LN - leave node, IN - internal node) "
            "left child / right child / feature / threshold / node_depth / "
            "majority class (starts with index 0)/ "
            "probabilites for each class"
        )

        for tree_idx, est in enumerate(forest):
            t = est.tree_
            n_nodes = t.node_count
            children_left = t.children_left  # type: ignore
            children_right = t.children_right  # type: ignore

            node_depth = np.zeros(shape=n_nodes, dtype=np.int64)
            is_leaves = np.zeros(shape=n_nodes, dtype=bool)
            stack: List[Tuple[int, int]] = [(0, 0)]

            out.append(f"\n\n[TREE {tree_idx}]\nNB_NODES: {n_nodes}")

            while stack:
                node_id, depth = stack.pop()
                node_depth[node_id] = depth
                if children_left[node_id] != children_right[node_id]:
                    stack.append((int(children_left[node_id]), depth + 1))  # type: ignore
                    stack.append((int(children_right[node_id]), depth + 1))  # type: ignore
                else:
                    is_leaves[node_id] = True

            for i in range(n_nodes):
                node_values = np.asarray(t.value[i][0], dtype=np.float64)  # type: ignore
                class_idx = int(np.argmax(node_values))
                if is_leaves[i]:
                    prob_sum = float(node_values.sum())
                    if prob_sum > 0.0:
                        probs = node_values / prob_sum
                    else:
                        probs = np.zeros(nb_classes, dtype=np.float64)
                        probs[class_idx] = 1.0
                    out.append(
                        f"\n{i} LN -1 -1 -1 -1 {int(node_depth[i])} {class_idx} "
                        + " ".join([f"{probs[j]:.17g}" for j in range(nb_classes)])
                    )  # type: ignore
                else:
                    out.append(
                        f"\n{i} IN {int(children_left[i])} {int(children_right[i])} "  # type: ignore
                        f"{int(t.feature[i])} {float(t.threshold[i])} {int(node_depth[i])} -1"  # type: ignore
                        + " -1"
                        * nb_classes
                    )

        out.append("\n\n")
        return "".join(out)

    # -------- CSV writers for BA-Trees resources --------

    @staticmethod
    def _write_csv_xy(
        columns_names: List[str],
        path: Path,
        X_: np.ndarray[Any, np.dtype[np.float64]],
        y: np.ndarray[Any, np.dtype[np.float64]],
    ) -> None:
        """Export a split with the target in the last column."""
        X_w = np.asarray(X_, dtype=np.float64)
        y = np.asarray(y).reshape(-1, 1)
        if X_w.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of rows.")
        M_w = np.concatenate([X_w, y], axis=1)
        columns = columns_names + ["target"]
        df = pd.DataFrame(M_w, columns=columns)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")

    # -------- BA-tree parser --------

    @staticmethod
    def _parse_ba_tree_file(path: Union[str, Path]) -> BornAgainTree:
        p = Path(path)
        text = p.read_text(encoding="utf-8", errors="replace")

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
            raise ValueError("Could not parse any nodes from BA-tree output.\n")

        internal_feats = [
            n.feature for n in nodes.values() if n.kind == "IN" and n.feature >= 0
        ]
        if n_features_guess is None:
            n_features_guess = (max(internal_feats) + 1) if internal_feats else 0

        leaf_preds = [
            n.pred_class for n in nodes.values() if n.kind == "LN" and n.pred_class >= 0
        ]
        if n_classes_guess is None:
            n_classes_guess = (max(leaf_preds) + 1) if leaf_preds else 1

        return BornAgainTree(
            nodes=nodes,
            n_features=n_features_guess,
            n_classes=n_classes_guess,
            root_id=0,
        )

    # -------- Public API: write resources + run --------

    def _resource_id(self) -> str:
        return self.resource_id or str(self.experiment_number)

    def prepare_resources(
        self,
        dataset_name: str,
        columns_names: List[str],
        X_train: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]],
        y_train: Union[np.ndarray[Any, np.dtype[np.int64]], List[int], List[float]],
        X_test: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]],
        y_test: Union[np.ndarray[Any, np.dtype[np.int64]], List[int], List[float]],
        rf: RandomForestClassifier,
        feature_types: List[str],
    ) -> Dict[str, Any]:
        """Export the forest and splits, keeping the input schema read-only."""
        if len(feature_types) != rf.n_features_in_:
            raise ValueError("Feature types do not match the fitted forest.")
        resource_id = self._resource_id()

        ds_dir = self.datasets_dir / dataset_name
        fr_dir = self.forests_dir / dataset_name

        train_csv = ds_dir / f"{dataset_name}.train{resource_id}.csv"
        test_csv = ds_dir / f"{dataset_name}.test{resource_id}.csv"
        feat_csv = ds_dir / f"{dataset_name}.featurelist.csv"

        forest_txt = fr_dir / f"{dataset_name}.RF{resource_id}.txt"

        if not feat_csv.is_file():
            raise FileNotFoundError(f"Missing feature types: {feat_csv}")

        # Train/test always indexed
        if (not self.overwrite) and train_csv.exists():
            raise FileExistsError(
                f"{train_csv} exists but overwrite=False (this should not happen with allocator)."
            )
        if (not self.overwrite) and test_csv.exists():
            raise FileExistsError(
                f"{test_csv} exists but overwrite=False (this should not happen with allocator)."
            )

        self._write_csv_xy(columns_names, train_csv, X_train, y_train)  # type: ignore
        self._write_csv_xy(columns_names, test_csv, X_test, y_test)  # type: ignore

        # RF file and header must reference the same train resource id.
        forest_txt.parent.mkdir(parents=True, exist_ok=True)
        forest_txt.write_text(
            self.rf_to_batrees_txt(
                rf, dataset_name=dataset_name, fold_index=resource_id
            ),
            encoding="utf-8",
        )

        return {
            "experiment_index": self.experiment_number,
            "resource_id": resource_id,
            "forest_txt": forest_txt,
            "train_csv": train_csv,
            "test_csv": test_csv,
            "featurelist_csv": feat_csv,
        }

    def run_ba_trees(
        self,
        dataset_name: str,
        experiment_index: int,
        objective: int | None = None,
        seed: int = 1,
        max_trees: Optional[int] = None,
        output_prefix: Optional[str] = None,
        encoded_features: Optional[str] = None,
        sampled_cells: Optional[int] = None,
        resource_id: Optional[str] = None,
        policy: Optional[str] = None,
        progress_interval: Optional[int] = None,
        certification_limit: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        max_memory_gb: Optional[float] = None,
    ) -> Tuple[Path, Path]:
        """Run bornAgain and return the tree and statistics paths."""
        resource_identifier = resource_id or self.resource_id or str(experiment_index)
        forest_txt = (
            self.forests_dir
            / dataset_name
            / f"{dataset_name}.RF{resource_identifier}.txt"
        )
        if not forest_txt.exists():
            raise FileNotFoundError(f"Forest file not found: {forest_txt}")
        objective = self.objective if objective is None else objective
        if int(objective) != self.objective:
            raise ValueError(
                f"BATreesAPI was initialized for objective {self.objective}, "
                f"but run_ba_trees received objective {objective}."
            )

        prefix_name = output_prefix or self.get_output_prefix_name(
            dataset_name=dataset_name,
            experiment_index=experiment_index,
            objective=objective,
            resource_id=resource_identifier,
        )
        prefix_path = (self.forests_dir / dataset_name / prefix_name).resolve()

        if sampled_cells is not None:
            if int(sampled_cells) <= 0:
                raise ValueError("sampled_cells must be strictly positive.")
            if self.auto_build and not self._rebuilt_for_sampled_cells:
                # The heuristic sampling budget is exposed through the bornAgain CLI.
                # Rebuild once so an existing binary is refreshed with the new flag.
                self.build()
                self._rebuilt_for_sampled_cells = True

        selected_executable = self._ensure_executable()

        cmd = [
            str(selected_executable),
            str(forest_txt.resolve()),
            str(prefix_path),  # prefix (no extension)
            "-obj",
            str(objective),
            "-seed",
            str(seed),
        ]
        featurelist_csv = (
            self.datasets_dir / dataset_name / f"{dataset_name}.featurelist.csv"
        )
        if featurelist_csv.exists():
            cmd += ["-featurelist", str(featurelist_csv.resolve())]
        if encoded_features is not None and int(objective) in {4, 5, 6, 7}:
            print(
                f"-- Passing encoded features dataset={dataset_name} to bornAgain: {encoded_features}"
            )
            cmd += ["-onehot", encoded_features]
        train_csv = (
            self.datasets_dir
            / dataset_name
            / f"{dataset_name}.train{resource_identifier}.csv"
        )
        if objective in {5, 7} and train_csv.exists():
            cmd += ["-traincsv", str(train_csv.resolve())]
        if max_trees is not None:
            cmd += ["-trees", str(int(max_trees))]
        if sampled_cells is not None:
            cmd += ["-samples", str(int(sampled_cells))]
        tree_expected = Path(str(prefix_path) + ".tree")
        out_expected = Path(str(prefix_path) + ".out")
        selected_policy = normalize_heuristic_policy(policy or self.policy)
        env = os.environ.copy()
        env["BA_HEURISTIC_SPLIT_STRATEGY"] = selected_policy
        selected_max_memory_gb = (
            self.max_memory_gb if max_memory_gb is None else max_memory_gb
        )
        if selected_max_memory_gb is not None:
            selected_max_memory_gb = float(selected_max_memory_gb)
            if selected_max_memory_gb <= 0:
                raise ValueError("max_memory_gb must be strictly positive.")
            env["BA_MAX_MEMORY_GB"] = f"{selected_max_memory_gb:.12g}"
        if progress_interval is not None:
            progress_interval_int = int(progress_interval)
            if progress_interval_int <= 0:
                raise ValueError("progress_interval must be strictly positive.")
            env["BA_HEURISTIC_PROGRESS_INTERVAL"] = str(progress_interval_int)
        budget = certification_budget(objective, certification_limit)
        if budget is not None:
            env["BA_INNER_MIN_RECTANGLES"] = str(budget)
            env.setdefault("BA_INNER_LIVE_FIRST", "1")

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.dp_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                env=env,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            raise BATreesRunTimeout(
                timeout_seconds=float(timeout_seconds or 0.0),
                stdout=stdout,
                cmd=cmd,
                tree_path=tree_expected,
                out_path=out_expected,
            ) from exc

        if proc.returncode != 0:
            raise RuntimeError(f"bornAgain failed (exit {proc.returncode}).\n{proc.stdout}")
        for expected in (tree_expected, out_expected):
            if not expected.is_file() or not expected.stat().st_size:
                raise RuntimeError(f"Missing or empty output {expected}.\n{proc.stdout}")
        return tree_expected, out_expected

    def convert(
        self,
        rf: RandomForestClassifier,
        columns_names: List[str],
        X_train: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]],
        y_train: Union[np.ndarray[Any, np.dtype[np.float64]], List[int], List[float]],
        X_test: Union[np.ndarray[Any, np.dtype[np.float64]], List[List[float]]],
        y_test: Union[np.ndarray[Any, np.dtype[np.float64]], List[int], List[float]],
        dataset_name: str,
        feature_types: List[str],
        objective: int | None = None,
        seed: int = 1,
        max_trees: Optional[int] = None,
        encoded_features: Optional[str] = None,
        output_prefix: Optional[str] = None,
        sampled_cells: Optional[int] = None,
        policy: Optional[str] = None,
        progress_interval: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        max_memory_gb: Optional[float] = None,
        certification_limit: int | None = None,
    ) -> BornAgainTree:
        """
        End-to-end:
          1) write resources (forest + datasets + featurelist)
          2) run bornAgain
          3) parse output decision tree and return it
        """
        print("Preparing resources...")
        paths = self.prepare_resources(
            columns_names=columns_names,
            dataset_name=dataset_name,
            X_train=X_train,
            y_train=y_train,  # type: ignore
            X_test=X_test,
            y_test=y_test,  # type: ignore
            rf=rf,
            feature_types=feature_types,
        )
        experiment_index = int(paths["experiment_index"])
        resource_id = str(paths["resource_id"])
        tree_path, _ = self.run_ba_trees(
            dataset_name=dataset_name,
            experiment_index=experiment_index,
            objective=objective,
            seed=seed,
            max_trees=max_trees,
            encoded_features=encoded_features,
            output_prefix=output_prefix,
            sampled_cells=sampled_cells,
            resource_id=resource_id,
            policy=policy,
            progress_interval=progress_interval,
            timeout_seconds=timeout_seconds,
            max_memory_gb=max_memory_gb,
            certification_limit=certification_limit,
        )

        print("Parsing output BA-tree...")
        return self._parse_ba_tree_file(tree_path)


def get_hyper_rectangles_from_ba_tree(
    ba_tree: BornAgainTree,
    feature_mins: np.ndarray[Any, np.dtype[np.float64]],
    feature_maxs: np.ndarray[Any, np.dtype[np.float64]],
    eps: float | None = 1e-6,
    include_uncertified: bool = False,
) -> list[list[HRectangle]]:
    n_classes = ba_tree.n_classes
    rects_by_class: list[list[HRectangle]] = [[] for _ in range(n_classes)]

    def dfs(
        node_id: int,
        lb: np.ndarray[Any, np.dtype[np.float64]],
        ub: np.ndarray[Any, np.dtype[np.float64]],
    ) -> None:
        node = ba_tree.nodes[node_id]
        if node.kind == "LN":
            if not include_uncertified and not getattr(node, "certified", True):
                return
            if np.any(lb > ub):
                return
            c = int(node.pred_class)
            rects_by_class[c].append(
                HRectangle(
                    lb=lb.copy(),
                    ub=ub.copy(),
                    name=f"leaf{node_id}",
                    class_label=c,
                    leaf_id=node_id,
                    certified=getattr(node, "certified", True),
                )
            )
            return

        f = int(node.feature)
        t = float(node.threshold)

        if eps is None:
            # sklearn evaluates queries as float32. Use the two adjacent
            # representable values on opposite sides of the actual split.
            left = np.float32(t)
            if float(left) > t:
                left = np.nextafter(left, np.float32(-np.inf))
            right = np.nextafter(left, np.float32(np.inf))
        else:
            left, right = t, t + eps

        lb_left, ub_left = lb.copy(), ub.copy()
        ub_left[f] = min(ub_left[f], float(left))
        dfs(node.left, lb_left, ub_left)

        lb_right, ub_right = lb.copy(), ub.copy()
        lb_right[f] = max(lb_right[f], float(right))
        dfs(node.right, lb_right, ub_right)

    dfs(ba_tree.root_id, feature_mins.copy(), feature_maxs.copy())
    return rects_by_class


def extract_forest_regions(
    forest: RandomForestClassifier,
    *,
    bounds: list[tuple[float, float]] | None,
    data: np.ndarray | None,
    feature_types: list[str] | None,
    onehot_groups: list[list[int]] | None,
    objective: int,
    certification_limit: int | None,
) -> list[list[HRectangle]]:
    """Extract a fitted forest without storing user data in the package."""
    n_features = forest.n_features_in_
    if forest.n_outputs_ != 1:
        raise ValueError("CF-Maps requires a single-output classification forest.")
    if data is not None:
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or not len(data) or data.shape[1] != n_features:
            raise ValueError("data must have one column per forest feature.")
        if not np.isfinite(data).all():
            raise ValueError("data must contain finite values.")
    if bounds is not None:
        limits = np.asarray(bounds, dtype=float)
        if limits.shape != (n_features, 2) or not np.isfinite(limits).all():
            raise ValueError("Supply one finite (minimum, maximum) pair per feature.")
        lower, upper = limits.T
        if np.any(lower > upper):
            raise ValueError("Each lower bound must be at most its upper bound.")
    elif data is not None:
        lower, upper = data.min(axis=0), data.max(axis=0)
    else:
        upper = np.full(n_features, np.finfo(np.float32).max, dtype=float)
        lower = -upper

    with TemporaryDirectory(prefix="cfmaps-") as folder:
        api = BATreesAPI(
            repo_dir=Path(__file__).parent,
            experiment_number=1,
            objective=objective,
            resources_dir=Path(folder),
        )
        inputs = api.datasets_dir / "custom"
        exports = api.forests_dir / "custom"
        inputs.mkdir(parents=True)
        exports.mkdir(parents=True)
        (exports / "custom.RF1.txt").write_text(
            api.rf_to_batrees_txt(forest, "custom", 1), encoding="utf-8"
        )
        if feature_types is not None:
            (inputs / "custom.featurelist.csv").write_text(
                ",".join(feature_types), encoding="utf-8"
            )
        if data is not None and objective == 7:
            pd.DataFrame(data).to_csv(inputs / "custom.train1.csv", index=False)
        groups = ";".join(",".join(map(str, group)) for group in onehot_groups or [])
        tree_path, _ = api.run_ba_trees(
            dataset_name="custom",
            experiment_index=1,
            max_trees=len(forest.estimators_),
            encoded_features=groups or None,
            certification_limit=certification_limit,
        )
        tree = api._parse_ba_tree_file(tree_path)
    return get_hyper_rectangles_from_ba_tree(
        tree, lower, upper, eps=None, include_uncertified=True
    )
