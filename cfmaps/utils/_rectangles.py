from typing import Any

import numpy as np


class HRectangle:
    _eps: float = 1e-8

    def __init__(
        self,
        lb: np.ndarray[Any, np.dtype[np.float64]],
        ub: np.ndarray[Any, np.dtype[np.float64]],
        name: str,
        class_label: int,
        leaf_id: int,
        certified: bool = True,
    ) -> None:
        self.lb = lb
        self.ub = ub
        self.name = name
        self.class_label = class_label
        self.leaf_id = leaf_id
        self.certified = bool(certified)

    def __repr__(self):
        return f"Rectangle(lb={self.lb}, ub={self.ub})"

    def __str__(self):
        return f"Rectangle(name={self.name}, class_label={self.class_label}, lb={self.lb}, ub={self.ub})"

    def generate_samples(
        self,
        n_samples: int,
        seed: int = 42,
        boundary: bool = True,
        random: bool = False,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """
        Generate n random rectangles within the bounds defined by self.lb and self.up.
        """
        if boundary:
            return self._generate_boundary_samples(n_samples, seed, random)
        else:
            return self._generate_samples(n_samples, seed)

    def _generate_samples(
        self,
        n_samples: int,
        seed: int = 42,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        generator = np.random.default_rng(seed)
        lo = self.lb
        hi = self.ub
        pts = generator.uniform(lo, hi, size=(n_samples, len(lo)))
        return pts

    def _generate_boundary_samples(
        self,
        n_samples: int,
        seed: int = 42,
        random: bool = False,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        generator = np.random.default_rng(seed)
        lo = self.lb
        hi = self.ub
        dim = len(lo)
        if random:
            pts = generator.uniform(lo, hi, size=(n_samples, dim))
            n_per_dim = n_samples // dim
            for i in range(dim):
                h = (i + 1) * n_per_dim
                pts[h - n_per_dim : h, i] = np.random.choice(
                    [lo[i], hi[i]], size=n_per_dim
                )
        else:
            F = 2 * dim
            base = n_samples // F
            remainder = n_samples % F
            face_pts: list[np.ndarray[Any, np.dtype[np.float64]]] = []
            for f in range(F):
                pts_face = self._face_points(f, base, remainder, dim, lo, hi)
                face_pts.append(pts_face)
            pts = np.vstack(face_pts)
        return pts

    def _face_points(
        self,
        f: int,
        base: int,
        remainder: int,
        dim: int,
        lo: np.ndarray[Any, np.dtype[np.float64]],
        hi: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        n_face = base + (1 if f < remainder else 0)
        i_dim = f // 2
        side = f % 2
        coord_fixed = lo[i_dim] if side == 0 else hi[i_dim]

        axes = [j for j in range(dim) if j != i_dim]
        dlo = lo[axes]
        dhi = hi[axes]

        m = int(np.ceil(n_face ** (1 / (dim - 1))))
        grids: list[
            np.ndarray[
                Any,
                np.dtype[np.float64],
            ]
        ] = [np.linspace(dlo[k], dhi[k], m) for k in range(dim - 1)]

        mesh = np.meshgrid(*grids, indexing="ij")
        coords = np.stack([m.flatten() for m in mesh], axis=1)

        if len(coords) > n_face:
            idxs = np.round(np.linspace(0, len(coords) - 1, n_face)).astype(int)
            coords = coords[idxs]

        pts_face = np.zeros((len(coords), dim))
        pts_face[:, i_dim] = coord_fixed
        for k, ax in enumerate(axes):
            pts_face[:, ax] = coords[:, k]
        return pts_face

    def get_nearest_point(
        self, x: np.ndarray[Any, np.dtype[np.float64]]
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """
        Get the nearest point to x within the rectangle.
        """
        lb = np.array(self.lb, dtype=x.dtype)
        ub = np.array(self.ub, dtype=x.dtype)
        nearest_point = np.clip(x, a_min=lb, a_max=ub)
        return nearest_point
