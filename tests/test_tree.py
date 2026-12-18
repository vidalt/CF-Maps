import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from cfmaps.utils._tree import tree_parser

# ploting the tree


@pytest.mark.parametrize("seed", [i for i in range(5)])
@pytest.mark.parametrize("n_samples", [100, 200])
def test_tree_parser(
    seed: int,
    n_samples: int,
):
    N = n_samples // 2
    generator = np.random.default_rng(seed)
    X_1 = np.array(generator.uniform(0, 1.0, size=(N, 3)))
    X_2 = np.array(generator.uniform(0.8, 2, size=(N, 3)))
    X = np.concatenate((X_1, X_2), axis=0) / 2
    y = np.concatenate((np.zeros(N), np.ones(N)), axis=0)
    clf = DecisionTreeClassifier()
    clf.fit(X, y)
    rectangles = tree_parser(clf)
    assert len(rectangles) == 2

    for i in range(2):
        for rectangle in rectangles[i]:
            assert rectangle.class_label == i
            assert rectangle.lb.shape == (3,)
            assert rectangle.ub.shape == (3,)
            assert rectangle.lb[0] <= rectangle.ub[0]
            assert rectangle.lb[1] <= rectangle.ub[1]
            assert rectangle.lb[2] <= rectangle.ub[2]
            assert rectangle.lb[0] >= 0
            assert rectangle.ub[0] <= 2
            children_left = clf.tree_.children_left  # type: ignore
            children_right = clf.tree_.children_right  # type: ignore
            assert children_left[rectangle.leaf_id] == -1
            assert children_right[rectangle.leaf_id] == -1
