from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

FeatureType = Literal[
    "F", "D", "E", "B"
]  # Float/continuous, Discrete/int, Enum/categorical, Binary


@dataclass(frozen=True)
class _LeafBox:
    low: np.ndarray[Any, np.dtype[np.float64]]  # shape (d,)
    high: np.ndarray[Any, np.dtype[np.float64]]  # shape (d,)


class LiRE:
    """
    LiRE (LIve REgion extraction) for sklearn RandomForestClassifier (axis-aligned trees).

    What it extracts:
      - "Live regions" are the forest regions (intersection of one leaf per tree)
        that are actually visited by at least one data point X.
      - For axis-aligned trees, each region is a hyper-rectangle (box) defined by bounds a <= x <= b.

    Output format:
      self.rectangles: List[{"low": np.ndarray, "high": np.ndarray, "label": Any}]
    """

    def __init__(
        self,
        model: RandomForestClassifier,
        X: Union[np.ndarray[Any, np.dtype[np.float64]], Sequence[Sequence[float]]],
        *,
        clip_to_data_bounds: bool = True,
        n_jobs_apply: Optional[int] = None,
    ) -> None:
        if not hasattr(model, "estimators_") or not hasattr(model, "n_features_in_"):
            raise ValueError(
                "RandomForestClassifier must be fitted before passing to LiRE."
            )

        self.model: RandomForestClassifier = model
        self.X: np.ndarray[Any, np.dtype[np.float64]] = np.asarray(X, dtype=float)
        if self.X.ndim != 2:
            raise ValueError(
                f"X must be 2D (n_samples, n_features). Got shape={self.X.shape}."
            )

        self.n_samples, self.n_features = self.X.shape
        if self.n_features != int(self.model.n_features_in_):
            raise ValueError(
                f"X has {self.n_features} features, but model expects {self.model.n_features_in_}."
            )

        self.clip_to_data_bounds = bool(clip_to_data_bounds)

        # Data bounds (used to replace +/- inf if requested)
        self.data_low = np.min(self.X, axis=0)
        self.data_high = np.max(self.X, axis=0)

        # Precompute per-tree leaf boxes
        self._trees: List[DecisionTreeClassifier] = list(self.model.estimators_)
        self._leaf_boxes_per_tree: List[Dict[int, _LeafBox]] = [
            self._compute_leaf_boxes_for_tree(tree) for tree in self._trees
        ]

        # Compute leaf ids per sample per tree and group into unique leaf-tuples
        self._region_to_indices: Dict[Tuple[int, ...], List[int]] = (
            self._extract_live_leaf_tuples(n_jobs_apply=n_jobs_apply)
        )

        # Build rectangles in requested format
        self.rectangles: List[Dict[str, Any]] = self._build_live_rectangles()

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def postprocess(
        self,
        feature_types: Sequence[FeatureType],
        feature_possible_values: Optional[Sequence[Sequence[Union[int, float]]]] = None,
        *,
        enum_strategy: Literal["split_values", "snap_interval"] = "split_values",
        drop_infeasible: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Modify/split rectangles to respect feature types.

        Types:
          - "F": continuous float, keep interval as-is.
          - "D": discrete integer, adjust to [ceil(low), floor(high)].
          - "B": binary, restrict to {0,1} (may split into 1 or 2 rectangles).
          - "E": enum/categorical (assumed numeric encoding), restrict to allowed values.
                 If enum_strategy == "split_values": split into one rectangle per allowed value.
                 If enum_strategy == "snap_interval": shrink interval to [min_allowed_in, max_allowed_in]
                                                     (NOTE: may still include invalid gaps).

        If feature_possible_values is provided, it is used for "E" and can also help "B".
        Returns the updated list (also stored back into self.rectangles).
        """
        if len(feature_types) != self.n_features:
            raise ValueError(
                f"feature_types must have length n_features={self.n_features}, got {len(feature_types)}."
            )

        if (
            feature_possible_values is not None
            and len(feature_possible_values) != self.n_features
        ):
            raise ValueError(
                "feature_possible_values must have one list per feature "
                f"(got {len(feature_possible_values)}, expected {self.n_features})."
            )

        # Normalize possible values
        possible_vals: List[Optional[np.ndarray[Any, np.dtype[np.float64]]]] = []
        if feature_possible_values is None:
            possible_vals = [None] * self.n_features  # type: ignore
        else:
            for vals in feature_possible_values:
                arr = np.asarray(list(vals), dtype=float)
                arr = np.unique(arr)
                arr.sort()
                possible_vals.append(arr)

        new_rects: List[Dict[str, Any]] = []
        for rect in self.rectangles:
            expanded = self._postprocess_one_rectangle(
                rect,
                feature_types=feature_types,
                possible_vals=possible_vals,
                enum_strategy=enum_strategy,
                drop_infeasible=drop_infeasible,
            )
            new_rects.extend(expanded)

        self.rectangles = new_rects
        return self.rectangles

    # ---------------------------------------------------------------------
    # Core extraction (LiRE live regions)
    # ---------------------------------------------------------------------
    def _extract_live_leaf_tuples(
        self, *, n_jobs_apply: Optional[int]
    ) -> Dict[Tuple[int, ...], List[int]]:
        """
        For each sample x_i, compute tuple of reached leaf ids (one per tree).
        Group samples by identical tuples => live regions.
        """
        # sklearn trees support apply(X) -> leaf node id per sample
        # For RandomForest, we can loop; parallelism is optional and not required.
        leaf_matrix = []
        for tree in self._trees:
            leaf_matrix.append(tree.apply(self.X).astype(np.int64))  # type: ignore
        # shape (n_trees, n_samples)
        leaf_matrix = np.stack(leaf_matrix, axis=0)  # type: ignore

        region_to_indices: Dict[Tuple[int, ...], List[int]] = {}
        for i in range(self.n_samples):  # type: ignore
            key = tuple(int(leaf_matrix[t, i]) for t in range(leaf_matrix.shape[0]))
            region_to_indices.setdefault(key, []).append(i)
        return region_to_indices

    def _build_live_rectangles(self) -> List[Dict[str, Any]]:
        """
        For each live region (leaf tuple), intersect the per-tree leaf boxes to get the forest region box.
        Label is the forest prediction for a representative point in that region (a data point).
        """
        rects: List[Dict[str, Any]] = []
        n_trees = len(self._trees)

        for leaf_tuple, idxs in self._region_to_indices.items():
            if len(leaf_tuple) != n_trees:
                # should never happen
                continue

            low = np.full(self.n_features, -np.inf, dtype=float)  # type: ignore
            high = np.full(self.n_features, np.inf, dtype=float)  # type: ignore

            for t, leaf_id in enumerate(leaf_tuple):
                lb = self._leaf_boxes_per_tree[t][leaf_id]
                low = np.maximum(low, lb.low)
                high = np.minimum(high, lb.high)

            if self.clip_to_data_bounds:
                low = np.maximum(low, self.data_low)
                high = np.minimum(high, self.data_high)

            # If numerically inconsistent, skip
            if np.any(low > high):
                continue

            # Label: forest prediction on a representative point from that region
            rep = self.X[idxs[0]][None, :]
            label = self.model.predict(rep)[0]

            rects.append({"low": low, "high": high, "label": label})

        return rects

    # ---------------------------------------------------------------------
    # Tree leaf-box computation
    # ---------------------------------------------------------------------
    def _compute_leaf_boxes_for_tree(
        self, tree: DecisionTreeClassifier
    ) -> Dict[int, _LeafBox]:
        """
        Compute axis-aligned bounds for every leaf node in a sklearn DecisionTree.
        Bounds are in input feature space as intervals (low, high] style depends on sklearn,
        but for our purposes we treat them as closed intervals [low, high].
        """
        t = tree.tree_
        d: int = int(self.n_features)  # type: ignore

        children_left = t.children_left  # type: ignore
        children_right = t.children_right  # type: ignore
        feature = t.feature  # type: ignore
        threshold = t.threshold  # type: ignore

        is_leaf = (children_left == -1) & (children_right == -1)  # type: ignore

        leaf_boxes: Dict[int, _LeafBox] = {}

        # DFS stack: (node_id, current_low, current_high)
        init_low = np.full(d, -np.inf, dtype=float)
        init_high = np.full(d, np.inf, dtype=float)
        stack: List[
            Tuple[
                int,
                np.ndarray[Any, np.dtype[np.float64]],
                np.ndarray[Any, np.dtype[np.float64]],
            ]
        ] = [(0, init_low, init_high)]

        while stack:
            node_id, low, high = stack.pop()

            if is_leaf[node_id]:
                leaf_boxes[int(node_id)] = _LeafBox(low=low, high=high)
                continue

            f = int(feature[node_id])  # type: ignore
            thr = float(threshold[node_id])  # type: ignore

            # Left child: x[f] <= thr  => high[f] = min(high[f], thr)
            l_id = int(children_left[node_id])  # type: ignore
            low_l = low.copy()
            high_l = high.copy()
            high_l[f] = min(high_l[f], thr)

            # Right child: x[f] > thr (strict).
            # Sklearn tree inference compares in float32, so we nudge by one float32 ULP
            # above thr to avoid collapsing back to x == thr at prediction time.
            r_id = int(children_right[node_id])  # type: ignore
            low_r = low.copy()
            high_r = high.copy()
            thr_strict = float(
                np.nextafter(np.float32(thr), np.float32(np.inf), dtype=np.float32)
            )
            low_r[f] = max(low_r[f], thr_strict)

            stack.append((l_id, low_l, high_l))
            stack.append((r_id, low_r, high_r))

        return leaf_boxes

    # ---------------------------------------------------------------------
    # Postprocessing helpers
    # ---------------------------------------------------------------------
    def _postprocess_one_rectangle(
        self,
        rect: Dict[str, Any],
        *,
        feature_types: Sequence[FeatureType],
        possible_vals: Sequence[Optional[np.ndarray[Any, np.dtype[np.float64]]]],
        enum_strategy: Literal["split_values", "snap_interval"],
        drop_infeasible: bool,
    ) -> List[Dict[str, Any]]:
        low0 = np.asarray(rect["low"], dtype=float).copy()
        high0 = np.asarray(rect["high"], dtype=float).copy()
        label = rect.get("label", None)

        # We will build a set of rectangles by splitting when needed (B/E).
        rects: List[Dict[str, Any]] = [{"low": low0, "high": high0, "label": label}]

        for j, ftype in enumerate(feature_types):
            next_rects: List[Dict[str, Any]] = []

            for r in rects:
                low = r["low"].copy()
                high = r["high"].copy()

                if ftype == "F":
                    # Continuous: do nothing
                    next_rects.append(r)
                    continue

                if ftype == "D":
                    low[j] = np.ceil(low[j])
                    high[j] = np.floor(high[j])
                    if drop_infeasible and low[j] > high[j]:
                        continue
                    r2 = {"low": low, "high": high, "label": r["label"]}
                    next_rects.append(r2)
                    continue

                if ftype == "B":
                    # Restrict to {0,1}. Potentially split into up to 2 rectangles.
                    candidates = np.array([0.0, 1.0], dtype=float)
                    # If possible values given, use intersection with those.
                    pv = possible_vals[j]  # type: ignore
                    if pv is not None:
                        candidates = np.intersect1d(candidates, pv)

                    allowed = candidates[
                        (candidates >= low[j]) & (candidates <= high[j])
                    ]
                    if allowed.size == 0:
                        if not drop_infeasible:
                            next_rects.append(r)
                        continue

                    # Split into one rect per allowed value
                    for v in allowed:
                        low_b = low.copy()
                        high_b = high.copy()
                        low_b[j] = float(v)
                        high_b[j] = float(v)
                        next_rects.append(
                            {"low": low_b, "high": high_b, "label": r["label"]}
                        )
                    continue

                if ftype == "E":
                    pv = possible_vals[j]
                    if pv is None or pv.size == 0:
                        # No allowed values provided -> best effort: snap to integers like "D"
                        low[j] = np.ceil(low[j])
                        high[j] = np.floor(high[j])
                        if drop_infeasible and low[j] > high[j]:
                            continue
                        next_rects.append(
                            {"low": low, "high": high, "label": r["label"]}
                        )
                        continue

                    allowed = pv[(pv >= low[j]) & (pv <= high[j])]
                    if allowed.size == 0:
                        if not drop_infeasible:
                            next_rects.append(r)
                        continue

                    if enum_strategy == "snap_interval":
                        # Shrink to [min_allowed, max_allowed] (may include invalid gaps)
                        low_e = low.copy()
                        high_e = high.copy()
                        low_e[j] = float(allowed.min())
                        high_e[j] = float(allowed.max())
                        next_rects.append(
                            {"low": low_e, "high": high_e, "label": r["label"]}
                        )
                    else:
                        # Safe: split into one rect per allowed value
                        for v in allowed:
                            low_e = low.copy()
                            high_e = high.copy()
                            low_e[j] = float(v)
                            high_e[j] = float(v)
                            next_rects.append(
                                {"low": low_e, "high": high_e, "label": r["label"]}
                            )
                    continue

                raise ValueError(f"Unknown feature type: {ftype!r}")

            rects = next_rects

            if not rects:
                break

        return rects
