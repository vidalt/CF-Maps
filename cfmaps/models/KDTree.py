import heapq
import itertools
from typing import Any, List, Literal, Optional

import numpy as np

from cfmaps.utils._rectangles import HRectangle

from .BaseClassifier import BaseClassifier


class LpKdTreeClassifier(BaseClassifier):
    """
    Nearest-rectangle classifier using a branch-and-bound kd-tree
    for exact L_p distance (any p ∈ [1, infty]).
    """

    def __init__(
        self,
        rectangles: List[HRectangle],
        norm: int | Literal["inf"] = 2,
        leaf_size: int = 1,
        encoded_features: list[list[int]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.rectangles = rectangles
        self.norm: int | Literal["inf"] = norm
        self.leaf_size = leaf_size
        self.tree: Optional["LpKdTree"] = None
        self.d = rectangles[0].lb.shape[0]
        self.encoded_features = encoded_features

    def build(self) -> None:
        """
        Build the kd-tree with bounding-boxes over rectangles.
        """
        self.tree = LpKdTree(
            self.rectangles,
            norm=self.norm,
            leaf_size=self.leaf_size,
            encoded_features=self.encoded_features,
        )

    def predict(
        self, X: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.int64]]:
        if self.tree is None:
            raise ValueError("Tree not built yet. Call build() first.")
        preds: list[int] = []
        for x in X:
            x = x.reshape(-1)
            if x.shape[0] != self.d:
                raise ValueError(f"Input must have {self.d} features")
            idx = self.tree.nearest_rectangle(x)
            preds.append(idx)
        return np.array(preds, dtype=np.int64)


class LpKdTree:
    """
    KD-tree over HRectangles for exact nearest-rectangle queries under L_p.
    """

    class Node:
        __slots__ = ("lb", "ub", "split_dim", "split_val", "left", "right", "rects")

        def __init__(
            self,
            lb: np.ndarray[Any, np.dtype[np.float64]],
            ub: np.ndarray[Any, np.dtype[np.float64]],
            split_dim: Optional[int] = None,
            split_val: Optional[float] = None,
            left: Optional["LpKdTree.Node"] = None,
            right: Optional["LpKdTree.Node"] = None,
            rects: Optional[List[HRectangle]] = None,
        ):
            # bounding box of this node
            self.lb = lb
            self.ub = ub
            # for internal nodes
            self.split_dim = split_dim
            self.split_val = split_val
            self.left = left
            self.right = right
            # for leaves
            self.rects = rects

        def __lt__(self, other: "LpKdTree.Node") -> bool:
            return id(self) < id(other)

    def __init__(
        self,
        rectangles: List[HRectangle],
        norm: int | Literal["inf"] = 2,
        leaf_size: int = 1,
        encoded_features: list[list[int]] | None = None,
    ) -> None:
        self.norm = norm
        self.leaf_size = leaf_size
        self.encoded_features = encoded_features
        self.d = rectangles[0].lb.shape[0]
        # build tree
        self.root = self._build(rectangles)
        self.rectangles = rectangles
        self._rectangle_indices = {
            id(rectangle): i for i, rectangle in enumerate(rectangles)
        }

    def _build(self, rects: List[HRectangle]) -> Node:
        # compute bounding box for this set
        lbs = np.stack([r.lb for r in rects], axis=0)
        ubs = np.stack([r.ub for r in rects], axis=0)
        node_lb = lbs.min(axis=0)
        node_ub = ubs.max(axis=0)

        # make leaf
        if len(rects) <= self.leaf_size:
            return LpKdTree.Node(lb=node_lb, ub=node_ub, rects=rects)

        # choose split dimension by max variance of centroids
        cents = (lbs + ubs) / 2
        var = cents.var(axis=0)
        split_dim = int(var.argmax())
        # sort by centroid in that dim
        order = np.argsort(cents[:, split_dim])
        mid = len(rects) // 2
        left_rects: list[HRectangle] = [rects[i] for i in order[:mid]]
        right_rects: list[HRectangle] = [rects[i] for i in order[mid:]]
        split_val = float(cents[order[mid], split_dim])

        left = self._build(left_rects)
        right = self._build(right_rects)
        return LpKdTree.Node(
            lb=node_lb,
            ub=node_ub,
            split_dim=split_dim,
            split_val=split_val,
            left=left,
            right=right,
            rects=None,
        )

    def _mindist(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        lb: np.ndarray[Any, np.dtype[np.float64]],
        ub: np.ndarray[Any, np.dtype[np.float64]],
    ) -> float:
        # per-axis gap
        gap = np.maximum(np.maximum(lb - x, 0), x - ub)
        for group in self.encoded_features or []:
            assert x[group].sum() == 1.0, "One-hot group features must sum to 1"
            if gap[group].sum() > 1.0:
                # we need to make the gap 1 for one feature and 0 for the rest in this group
                gap[group] = gap[group] - (x[group] == 1.0).astype(float)

        if self.norm == "inf":
            return float(np.max(gap))
        return float(np.linalg.norm(gap, ord=float(self.norm)))

    def _rect_dist(
        self,
        x: np.ndarray[Any, np.dtype[np.float64]],
        r: HRectangle,
    ) -> float:
        # exact L_p distance from x to rectangle r
        gap = np.maximum(np.maximum(r.lb - x, 0), x - r.ub)
        for group in self.encoded_features or []:
            assert x[group].sum() == 1.0, "One-hot group features must sum to 1"
            if gap[group].sum() > 1.0:
                # we need to make the gap 1 for one feature and 0 for the rest in this group
                gap[group] = gap[group] - (x[group] == 1.0).astype(float)
        if self.norm == "inf":
            return float(np.max(gap))
        return float(np.linalg.norm(gap, ord=float(self.norm)))

    def nearest_rectangle(self, x: np.ndarray[Any, np.dtype[np.float64]]) -> int:
        index, _ = self.nearest_rectangle_with_distance(x)
        return index

    def nearest_rectangle_with_distance(
        self, x: np.ndarray[Any, np.dtype[np.float64]]
    ) -> tuple[int, float]:
        best_dist = float("inf")
        best_idx = None

        counter = itertools.count()
        heap: list[tuple[float, int, LpKdTree.Node]] = []

        # push root
        d0 = self._mindist(x, self.root.lb, self.root.ub)
        heapq.heappush(heap, (d0, next(counter), self.root))

        while heap:
            d_lb, _, node = heapq.heappop(heap)
            if d_lb >= best_dist:
                break

            if node.rects is not None:
                for rect in node.rects:
                    d_exact = self._rect_dist(x, rect)
                    if d_exact < best_dist:
                        best_dist = d_exact
                        best_idx = self._rectangle_indices[id(rect)]
            else:
                dl = self._mindist(x, node.left.lb, node.left.ub)  # type: ignore
                if dl < best_dist:
                    heapq.heappush(heap, (dl, next(counter), node.left))  # type: ignore
                dr = self._mindist(x, node.right.lb, node.right.ub)  # type: ignore
                if dr < best_dist:
                    heapq.heappush(heap, (dr, next(counter), node.right))  # type: ignore

        if best_idx is None:
            raise ValueError("No rectangle found")
        return best_idx, best_dist
