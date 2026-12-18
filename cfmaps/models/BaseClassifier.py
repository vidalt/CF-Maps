from typing import Any

import numpy as np
from matplotlib.patches import Rectangle

from cfmaps.utils._rectangles import HRectangle


class BaseClassifier:
    """
    Base class for classifiers.
    """

    def __init__(self, norm: str = "1", **kwargs: Any) -> None:
        """
        Initialize the classifier.
        """
        assert norm == "1", "Only l1 norm is supported"
        self.norm = norm
        pass

    def fit(
        self,
        X: np.ndarray[Any, np.dtype[np.float64]],
        y: np.ndarray[Any, np.dtype[np.int64]],
        *,
        batch_size: int = 32,
        **kwargs: Any,
    ) -> None:
        """
        Fit the classifier to the training data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data.
        y : array-like, shape (n_samples,)
            Target values.
        """
        raise NotImplementedError("fit method not implemented")

    def predict(
        self, X: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        """
        Predict the class labels for the input data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        array-like, shape (n_samples,)
            Predicted class labels.
        """
        raise NotImplementedError("predict method not implemented")

    def predict_proba(
        self, X: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """
        Predict the class probabilities for the input data.
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Input data.
        Returns
        -------
        array-like, shape (n_samples, n_classes)
            Predicted class probabilities.
        """
        raise NotImplementedError("predict_proba method not implemented")

    def plot_decision_boundary(
        self,
        ax: Any,
        rectangles: list[HRectangle],
        data: np.ndarray[Any, np.dtype[np.float64]] | None = None,
        shift: float = 0.1,
        step: float = 0.001,
    ) -> None:
        """
        Plot the decision boundary of the classifier.
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on.
        """
        r_test = rectangles[0]
        y = np.array([r.leaf_id for r in rectangles])
        assert r_test.lb.shape[0] == 2, "Only 2D decision boundaries are supported"
        x_min, x_max = r_test.lb[0] - shift, r_test.ub[0] + shift
        y_min, y_max = r_test.lb[1] - shift, r_test.ub[1] + shift
        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, step), np.arange(y_min, y_max, step)
        )
        for r in rectangles:
            lb0, lb1 = r.lb
            ub0, ub1 = r.ub
            ax.add_patch(
                Rectangle(
                    (lb0, lb1),
                    ub0 - lb0,
                    ub1 - lb1,
                    fill=False,
                    edgecolor="black",
                    lw=1,
                )
            )
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z_ds = self.predict(grid_points)
        Z_ds = Z_ds.reshape(xx.shape)
        ax.contourf(xx, yy, Z_ds, alpha=0.8)
        if data is not None:
            ax.scatter(data[:, 0], data[:, 1], c=y, edgecolors="k")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("X-axis")
        ax.set_ylabel("Y-axis")
        ax.set_title("Decision Boundary")
