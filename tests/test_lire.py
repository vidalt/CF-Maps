from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cfmaps import CFMapsGenerator


def test_lire_respects_strict_right_split_boundary() -> None:
    """
    For sklearn trees, right branches use a strict condition x > threshold.
    LiRE rectangles must therefore not project counterfactuals to x == threshold.
    """
    X = np.array([[0.0], [1.0]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)

    rf = RandomForestClassifier(
        n_estimators=1,
        max_depth=1,
        random_state=0,
        bootstrap=False,
    )
    rf.fit(X, y)

    threshold = float(rf.estimators_[0].tree_.threshold[0])  # type: ignore[index]

    lire = CFMapsGenerator(
        rf,
        backend="lire",
        data=X,
        feature_types=["F"],
        feature_possible_values=[[0.0, 1.0]],
    )
    lire.train_brute_force()

    x_query = np.array([0.2], dtype=np.float64)
    x_cf = lire.explain(x_query, desired_class=1)
    assert float(x_cf[0]) > threshold
    assert int(rf.predict(x_cf.reshape(1, -1))[0]) == 1
