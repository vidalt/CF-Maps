from functools import lru_cache
from typing import Any, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def collect_hyperplanes(
    rf: RandomForestClassifier,
) -> list[np.ndarray[Any, np.dtype[np.float64]]]:
    """Return sorted unique split thresholds for each feature across the forest."""

    p = rf.n_features_in_
    hyperplanes: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for j in range(p):
        ths_t: list[float] = []
        for tree in rf.estimators_:
            t = tree.tree_
            for node in range(t.node_count):
                f = t.feature[node]  # type: ignore[attr-defined]
                if f == j:
                    ths_t.append(t.threshold[node])  # type: ignore[attr-defined]
        ths: np.ndarray[Any, np.dtype[np.float64]] = np.unique(ths_t)
        hyperplanes.append(ths)
    return hyperplanes


def BATrees_Python(
    rf: RandomForestClassifier,
) -> Tuple[
    list[tuple[tuple[int, ...], tuple[int, ...], float]],
    list[np.ndarray[Any, np.dtype[np.float64]]],
]:
    """
    Given a trained RandomForestClassifier or RandomForestRegressor `rf`,
    returns a tuple:
      ([(z_L, z_R, label), ...], [hyperplanes])
    where z_L and z_R are integer tuples bounding the region,
    and label is the constant prediction on that region.

    ---------

    This function implements the dynamic programming approach as described in
    "Born-Again Tree Ensembles" by Vidal et al. (2020).
    """
    # Extract and sort thresholds for each feature
    p = rf.n_features_in_
    hyperplanes = collect_hyperplanes(rf)

    # Precompute unbounded midpoints for k=0 and k=m_j
    midpoints: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for th in hyperplanes:
        m = len(th)
        if m == 0:
            # no split on that feature: always use 0
            mid = np.array([0.0])
        else:
            # compute midpoints between thresholds
            mids = [(th[i] + th[i + 1]) / 2.0 for i in range(m - 1)]
            # for the two unbounded ends, extend by the gap of the nearest interval or 1.0
            if m > 1:
                delta0 = th[1] - th[0]
                deltam = th[-1] - th[-2]
            else:
                delta0 = deltam = 1.0
            mids.insert(0, th[0] - delta0)
            mids.append(th[-1] + deltam)
            mid = np.array(mids)
        midpoints.append(mid)

    # Helper: predict at a given cell-index tuple c = (c_0,...,c_{p-1})
    def predict_at_cell(c: tuple[int, ...]) -> float:
        x = np.empty(p, dtype=float)
        for j, cj in enumerate(c):
            x[j] = midpoints[j][cj]
        return rf.predict(x.reshape(1, -1))[0]

    # DP to compute (min_leaves, label_if_leaf, best_split)
    full_zL = tuple(0 for _ in range(p))
    full_zR = tuple(len(midpoints[j]) - 1 for j in range(p))

    @lru_cache(maxsize=None)
    def dp(
        zL: tuple[int, ...], zR: tuple[int, ...]
    ) -> tuple[int, float | None, tuple[int, int] | None]:
        # base: single cell
        if zL == zR:
            lbl = predict_at_cell(zL)
            return 1, lbl, None

        best_leaves = float("inf")
        best_split = None
        best_label = None

        # try all splits
        for j in range(p):
            low, high = zL[j], zR[j]
            if low == high:
                continue
            for ell in range(low, high):
                # left region = [zL, zR'] with zR'[j]=ell
                zR_left = list(zR)
                zR_left[j] = ell
                # right region = [zL', zR] with zL'[j]=ell+1
                zL_right = list(zL)
                zL_right[j] = ell + 1

                L1, lab1, _ = dp(zL, tuple(zR_left))
                L2, lab2, _ = dp(tuple(zL_right), zR)

                # if both children are single leaves of same label, can merge
                if L1 == 1 and L2 == 1 and lab1 == lab2:
                    leaves = 1
                    label = lab1
                else:
                    leaves = L1 + L2
                    label = None

                if leaves < best_leaves:
                    best_leaves = leaves
                    best_split = (j, ell)
                    best_label = label

                # simple bounding: if we're already worse than base-case homogeneous
                # (i.e. leaf with single label) we could stop early—but we skip that here

        return int(best_leaves), best_label, best_split

    # 4) Reconstruct leaves from DP
    def collect(
        zL: tuple[int, ...], zR: tuple[int, ...]
    ) -> list[tuple[tuple[int, ...], tuple[int, ...], float]]:
        _, label, split = dp(zL, zR)
        if label is not None:
            # homogeneous region => single leaf
            return [(zL, zR, label)]
        # otherwise, split and recurse
        j, ell = split  # type: ignore
        zR_left = list(zR)
        zR_left[j] = ell
        zL_right = list(zL)
        zL_right[j] = ell + 1
        left_leaves = collect(zL, tuple(zR_left))
        right_leaves = collect(tuple(zL_right), zR)
        return left_leaves + right_leaves

    # run reconstruction on full space
    return collect(full_zL, full_zR), hyperplanes
