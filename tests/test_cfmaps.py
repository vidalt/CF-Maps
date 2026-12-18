"""Regression checks for the renamed public API and exact index agreement."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from cfmaps import CFMapsGenerator
from cfmaps.utils._rectangles import HRectangle


@pytest.mark.parametrize("norm", [1, 2, "inf"])
def test_kdtree_matches_brute_force(norm):
    def region(low, high, label, leaf):
        return HRectangle(
            np.array(low, dtype=float),
            np.array(high, dtype=float),
            name=str(leaf),
            class_label=label,
            leaf_id=leaf,
        )

    rectangles = [
        [region([0, 0], [1, 1], 0, 0)],
        [region([2, 0], [3, 1], 1, 1), region([0, 3], [1, 4], 1, 2)],
    ]
    generator = CFMapsGenerator(rectangles=rectangles, norm=norm)
    queries = np.array([[0.2, 0.3], [0.8, 2.7], [1.5, 1.5]])
    generator.train_brute_force()
    expected = generator.explain(queries, desired_class=1)
    generator.train_kdtree()
    actual = generator.explain(queries, desired_class=1)
    p = np.inf if norm == "inf" else norm
    np.testing.assert_allclose(
        np.linalg.norm(actual - queries, ord=p, axis=1),
        np.linalg.norm(expected - queries, ord=p, axis=1),
    )


def test_default_forest_backend_is_implemented():
    X = np.array([[0.0], [0.25], [0.75], [1.0]])
    forest = RandomForestClassifier(
        n_estimators=1, max_depth=1, bootstrap=False, random_state=1
    ).fit(X, [0, 0, 1, 1])
    generator = CFMapsGenerator(forest, bounds=[(0.0, 1.0)])
    assert generator.certification_limit == 1_000_000
    generator.train_kdtree()
    rectangles, _ = generator.predict(np.array([0.0]), desired_class=1)
    assert rectangles[0].class_label == 1


def test_invalid_backend_reports_configuration_error():
    forest = RandomForestClassifier(n_estimators=1, random_state=1).fit(
        [[0], [1]], [0, 1]
    )
    with pytest.raises(ValueError, match="Unsupported rectangle extraction backend"):
        CFMapsGenerator(forest, backend="unknown")


def test_budgeted_iris_bounds_enclose_complete_distance():
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    X, y = load_iris(return_X_y=True)
    train, test, labels, _ = train_test_split(X, y, stratify=y, random_state=42)
    forest = RandomForestClassifier(
        n_estimators=10, max_depth=3, random_state=42
    ).fit(train, labels)
    limited = CFMapsGenerator(forest, data=train, certification_limit=5)
    full = CFMapsGenerator(forest, data=train, backend="complete")
    assert sum(r.certified for group in limited.rectangles for r in group) == 5
    assert full.certification_limit is None
    for model in (limited, full):
        model.train_kdtree()
    assert limited.uncertified_generator is not None
    assert full.uncertified_generator is None
    query = test[0]
    result = limited.explain_with_bounds(query, desired_class=1)
    exact = full.explain_with_bounds(query, desired_class=1)
    assert result["lower_bound"] <= exact["upper_bound"] <= result["upper_bound"]
    assert forest.predict([result["counterfactual"]])[0] == 1
    assert not result["certified_optimal"]


@pytest.mark.parametrize("limit", [0, -1, 2.5, True])
def test_bad_certification_budget_is_rejected_before_extraction(limit):
    with pytest.raises(ValueError, match="positive integer"):
        CFMapsGenerator(RandomForestClassifier(), certification_limit=limit)
