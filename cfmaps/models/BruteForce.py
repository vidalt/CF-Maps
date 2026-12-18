from typing import Any, Literal

import numpy as np

from cfmaps.utils._rectangles import HRectangle

from .BaseClassifier import BaseClassifier


class BruteForceClassifier(BaseClassifier):
    """
    Brute Force Classifier.
    """

    def __init__(
        self,
        rectangles: list[HRectangle],
        norm: int | Literal["inf"] = 1,
        encoded_features: list[list[int]] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the classifier.
        """
        super().__init__(**kwargs)
        self.norm = norm
        self.rectangles = rectangles
        self.encoded_features = encoded_features

    def fit(
        self,
        X: np.ndarray[Any, np.dtype[np.float64]],
        y: np.ndarray[Any, np.dtype[np.int64]],
        *,
        batch_size: int = 32,
        optimal: bool = True,
        **kwargs: Any,
    ) -> None:
        msg = "fit method not implemented for BruteForceClassifier use build method instead"
        raise NotImplementedError(msg)

    def predict(
        self, X: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        """
        Predict the class label for the input data.
        """
        predictions: list[int] = []
        for x in X:
            # Find the nearest rectangle to the point x
            x = x.reshape(1, -1)
            min_distance = float("inf")
            nearest_rectangle = None
            for i, rect in enumerate(self.rectangles):
                distance = self.distance_to_rectangle(x, rect)
                if distance < min_distance:
                    min_distance = distance
                    nearest_rectangle = i
            if nearest_rectangle is not None:
                predictions.append(nearest_rectangle)
        return np.array(predictions).astype(np.int64)

    def distance_to_rectangle(
        self, x: np.ndarray[Any, np.dtype[np.float64]], rect: HRectangle
    ) -> float:
        """
        Calculate the distance from a point to a rectangle.
        """
        proj = np.clip(x, rect.lb, rect.ub)
        norm = np.inf if self.norm == "inf" else int(self.norm)
        return float(np.linalg.norm((x - proj).flatten(), ord=norm))
