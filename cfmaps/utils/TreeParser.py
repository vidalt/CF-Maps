from typing import Any, Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cfmaps.utils._BATrees import BATrees_Python
from cfmaps.utils._LIRE import LiRE
from cfmaps.utils._rectangles import HRectangle


def infer_bounds_from_hyperplanes(
    hyperplanes: list[np.ndarray[Any, np.dtype[np.float64]]],
) -> list[tuple[float, float]]:
    """Heuristically extend observed thresholds to finite covering bounds."""

    bounds: list[tuple[float, float]] = []
    for hp in hyperplanes:
        if len(hp) == 0:
            bounds.append((-1.0, 1.0))
            continue
        if len(hp) == 1:
            span = max(abs(float(hp[0])), 1.0)
            bounds.append((float(hp[0]) - span, float(hp[0]) + span))
            continue
        delta0 = float(hp[1] - hp[0])
        deltam = float(hp[-1] - hp[-2])
        if abs(delta0) < 1e-12:
            delta0 = 1.0
        if abs(deltam) < 1e-12:
            deltam = 1.0
        bounds.append((float(hp[0]) - delta0, float(hp[-1]) + deltam))
    return bounds


def get_hyper_rectangles(
    rf: RandomForestClassifier,
    bounds: list[tuple[float, float]] | None = None,
    backend: Literal["python", "lire"] = "python",
    data: np.ndarray[Any, np.dtype[np.float64]] | None = None,
) -> list[np.ndarray[Any, np.dtype[np.float64]]]:
    """Extract the small illustration forest or the LIRE live regions."""
    bounds_used = bounds
    hyperplanes: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    if backend == "python":
        leaves, hyperplanes = BATrees_Python(rf)
    elif backend == "lire":

        def rect_to_ndarray(
            rect: dict[str, Any],
        ) -> np.ndarray[Any, np.dtype[np.float64]]:
            return np.array([rect["low"], rect["high"]]).T

        assert data is not None, "Data must be provided for LiRE backend."
        lire = LiRE(rf, data)
        return list(map(rect_to_ndarray, lire.rectangles))
    else:
        raise ValueError(f"Unsupported rectangle extraction backend: {backend}")

    if bounds_used is None:
        bounds_used = infer_bounds_from_hyperplanes(hyperplanes)
    if bounds is None:
        print(
            " WARNING : No bounds provided, using hyperplanes to compute bounds. "
            "This may lead to small hyper-rectangles if the hyperplanes are not "
            "well distributed."
        )

    boundaries: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for j in range(rf.n_features_in_):
        ths = hyperplanes[j]
        bounds_j = bounds_used[j]
        boundaries.append(np.concatenate(([bounds_j[0]], ths, [bounds_j[1]])))

    hyper_rectangles: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    for zL, zR, _ in leaves:  # type: ignore
        rect: list[tuple[float, float]] = []
        for j in range(rf.n_features_in_):
            lb = boundaries[j][zL[j]]
            ub = boundaries[j][zR[j] + 1]
            rect.append((float(lb), float(ub)))
        hyper_rectangles.append(np.array(rect))
    return hyper_rectangles


def parse_rf(
    rf: RandomForestClassifier,
    bounds: list[tuple[float, float]] | None = None,
    backend: Literal["python", "lire"] = "lire",
    data: np.ndarray[Any, np.dtype[np.float64]] | None = None,
) -> dict[int, list[HRectangle]]:
    """
    Parse a RandomForestClassifier and return a list of rectangles and their corresponding class labels.
    Each rectangle corresponds to a leaf node in the tree.
    """
    hyper_rectangles = get_hyper_rectangles(
        rf,
        bounds=bounds,
        backend=backend,
        data=data,
    )
    rectangles: dict[int, list[HRectangle]] = {i: [] for i in range(rf.n_classes_)}  # type: ignore
    for i, rect in enumerate(hyper_rectangles):
        center = (rect[:, 0] + rect[:, 1]) / 2
        class_label = rf.predict(center.reshape(1, -1))[0]
        rectangles[int(class_label)].append(
            HRectangle(
                lb=rect[:, 0],
                ub=rect[:, 1],
                name=f"Leaf {i} (class {class_label})",
                class_label=int(class_label),
                leaf_id=i,
            )
        )
    return rectangles
