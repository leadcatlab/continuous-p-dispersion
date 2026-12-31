from abc import ABC, abstractmethod
from math import pi

import numpy as np
from scipy.optimize import elementwise

# Components this close, relative to the largest, count as equal where a norm has a kink.
KINK = 1e-9


class Norm(ABC):
    unit_ball_volume: float  # kappa: a ball of radius D has volume kappa D^3

    @abstractmethod
    def __call__(self, vector: np.ndarray) -> np.ndarray:
        """
        For a given `vector`, compute its norm.
        """
        raise NotImplementedError(
            'Subclasses must implement the __call__ method to compute the norm of a vector.'
        )

    @abstractmethod
    def dual(self, n: np.ndarray) -> np.ndarray:
        """
        For a given `n`, compute its dual norm.
        """
        raise NotImplementedError(
            'Subclasses must implement the dual method to compute the dual norm of a vector.'
        )

    @abstractmethod
    def dual_vector(self, n: np.ndarray) -> np.ndarray:
        """
        For a given `n`, compute its dual vector u* such that n • u* = ||n||*.
        """
        raise NotImplementedError(
            'Subclasses must implement the dual_vector method to compute the dual vector of a vector.'
        )

    @abstractmethod
    def gradient(self, y: np.ndarray) -> np.ndarray:
        """
        For a given vector `y`, compute the vector g with ||g||* = 1 and g • y = ||y||.
        """
        raise NotImplementedError(
            'Subclasses must implement the gradient method to compute the gradient of a vector.'
        )

    def edge_gradient(
        self, offsets: np.ndarray, edges: np.ndarray, along: np.ndarray
    ) -> np.ndarray:
        """
        A gradient g of the distance from a point to an edge, given offset = point - nearest point. It is a gradient of
        the norm at the offset, so ||g||* = 1 and g . offset = ||offset||, and moving along the edge away from the
        nearest point q does not increase it: g . (other point of the edge - q) <= 0. Inside an edge that means
        g . edge = 0. A smooth norm has one gradient, which does all this by itself. A norm with kinks has many there,
        and must override this to pick a right one.

        :param offsets: Point minus nearest point, shape (k, 3).
        :param edges: The edge vectors, from start to end, shape (k, 3).
        :param along: How far along its edge each nearest point is, shape (k,).
        :return: The gradients, shape (k, 3).
        """
        return self.gradient(offsets)

    def edge_distance(
        self,
        points: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The nearest point on every edge to every point, in this norm. Works for any norm: the distance
        phi(t) = ||point - (start + t * (end - start))|| is convex in t, so its slope never decreases, and the
        minimum is where the slope changes sign. SciPy's bracketing root finder locates that on [0, 1] for all
        pairs at once, so __call__ and gradient must take arrays of shape (..., 3).

        :param points: The points, shape (n, 3).
        :param starts: The first endpoint of every edge, shape (m, 3).
        :param ends: The second endpoint of every edge, shape (m, 3). No edge may have length zero.
        :return: Two arrays of shape (n, m): how far along the edge its nearest point is, from 0 at the start to 1 at
            the end, and the distance to it.
        """
        edges = ends - starts
        gaps = points[:, None] - starts
        every_edge = np.broadcast_to(edges, gaps.shape)

        def slope(t: np.ndarray, gap: np.ndarray, edge: np.ndarray) -> np.ndarray:
            # Where the point is on the edge, gradient returns zeros, so the slope is 0 at this minimum.
            return -(self.gradient(gap - t[..., None] * edge) * edge).sum(axis=-1)

        # A slope that starts at 0 or more has its minimum at t = 0, and one that ends at 0 or less at t = 1.
        at_start = slope(np.zeros(gaps.shape[:2]), gaps, every_edge) >= 0
        at_end = ~at_start & (slope(np.ones(gaps.shape[:2]), gaps, every_edge) <= 0)
        along = np.where(at_end, 1.0, 0.0)

        inside = ~at_start & ~at_end
        if inside.any():
            inner_gaps, inner_edges = gaps[inside], every_edge[inside]

            # find_root drops the pairs it has finished, so it is given their numbers to pick them out.
            def slope_of(t: np.ndarray, pair: np.ndarray) -> np.ndarray:
                pair = pair.astype(int)
                return slope(t, inner_gaps[pair], inner_edges[pair])

            count = len(inner_gaps)
            result = elementwise.find_root(
                slope_of, (np.zeros(count), np.ones(count)), args=(np.arange(count),)
            )
            if not result.success.all():
                raise RuntimeError('The search for the nearest point on an edge did not converge.')
            along[inside] = result.x

        return along, self(gaps - along[:, :, None] * edges)

    def plane_distance(
        self, points: np.ndarray, normals: np.ndarray, vertices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The nearest point on every plane to every point, in this norm. The height h = N . (point - v) changes by at most
        ||N||* per unit of length, and by exactly that along the dual vector u* of N. So the distance is |h| / ||N||*,
        and the nearest point is point - (h / ||N||*) u*.

        :param points: The points, shape (n, 3).
        :param normals: A normal vector of every plane, shape (f, 3). Of any length other than zero.
        :param vertices: A point on every plane, shape (f, 3).
        :return: The nearest points, shape (n, f, 3), and the distances to them, shape (n, f). The nearest point of a
            face's plane need not be on the face.
        """
        heights = ((points[:, None] - vertices) * normals).sum(axis=-1)
        steps = heights / self.dual(normals)
        nearest = points[:, None] - steps[..., None] * self.dual_vector(normals)
        return nearest, np.abs(steps)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    # top / bottom, with 0 where bottom is 0.
    return np.divide(
        top, bottom, out=np.zeros(np.broadcast_shapes(top.shape, bottom.shape)), where=bottom != 0
    )


def _largest_sign(vector: np.ndarray) -> np.ndarray:
    # The sign of the component with the largest absolute value, the first one in a tie, and 0 in the other two.
    largest = np.abs(vector).argmax(axis=-1)[..., None]
    signs = np.zeros(vector.shape)
    np.put_along_axis(
        signs, largest, np.sign(np.take_along_axis(vector, largest, axis=-1)), axis=-1
    )
    return signs


def _best_kink(
    norm: Norm, gaps: np.ndarray, edges: np.ndarray, kinks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # For a piecewise linear phi the minimum is at an end of the edge or at a kink. A kink outside [0, 1] is moved to
    # an end, which is a candidate anyway. gaps is (n, m, 3), edges is (m, 3) and kinks is (n, m, k).
    ends = np.broadcast_to([0.0, 1.0], (*kinks.shape[:2], 2))
    times = np.concatenate([ends, np.clip(kinks, 0.0, 1.0)], axis=-1)
    distances = norm(gaps[:, :, None] - times[..., None] * edges[None, :, None])
    best = distances.argmin(axis=-1)[..., None]
    along = np.take_along_axis(times, best, axis=-1)[..., 0]
    return along, np.take_along_axis(distances, best, axis=-1)[..., 0]


class Euclidean(Norm):
    unit_ball_volume = 4 / 3 * pi

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        return np.linalg.norm(vector, axis=-1)

    def dual(self, n: np.ndarray) -> np.ndarray:
        return self(n)

    def dual_vector(self, n: np.ndarray) -> np.ndarray:
        return _ratio(n, self(n)[..., None])

    def gradient(self, y: np.ndarray) -> np.ndarray:
        return _ratio(y, self(y)[..., None])

    def edge_distance(
        self, points: np.ndarray, starts: np.ndarray, ends: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # The perpendicular projection onto the line, clamped to the edge.
        edges = ends - starts
        gaps = points[:, None] - starts
        along = np.clip((gaps * edges).sum(axis=-1) / (edges * edges).sum(axis=-1), 0.0, 1.0)
        return along, self(gaps - along[:, :, None] * edges)


class Taxicab(Norm):
    unit_ball_volume = 4 / 3  # the octahedron

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        return np.abs(vector).sum(axis=-1)

    def dual(self, n: np.ndarray) -> np.ndarray:
        return np.abs(n).max(axis=-1)

    def dual_vector(self, n: np.ndarray) -> np.ndarray:
        return _largest_sign(n)

    def gradient(self, y: np.ndarray) -> np.ndarray:
        return np.sign(y)

    def edge_gradient(
        self, offsets: np.ndarray, edges: np.ndarray, along: np.ndarray
    ) -> np.ndarray:
        # The nearest point is often at a kink, where a component of the offset is 0. Its entry in the gradient can be
        # anything in [-1, 1].
        zero = np.abs(offsets) <= KINK * np.abs(offsets).max(axis=-1, keepdims=True)
        g = np.where(zero, 0.0, np.sign(offsets))

        # Inside an edge: the entry that makes g . edge = 0.
        k = np.where(zero, np.abs(edges), 0.0).argmax(axis=-1)[:, None]
        edge_k = np.take_along_axis(edges, k, axis=-1)
        entry = np.clip(-_ratio((g * edges).sum(axis=-1, keepdims=True), edge_k), -1.0, 1.0)
        rows = np.flatnonzero(zero.any(axis=-1) & (along > KINK) & (along < 1 - KINK))
        g[rows, k[rows, 0]] = entry[rows, 0]

        # At an end: the entries that make g . edge as small as possible at the start, and as large at the end.
        for at_end, sign in ((along <= KINK, -1.0), (along >= 1 - KINK, 1.0)):
            g = np.where(at_end[:, None] & zero, sign * np.sign(edges), g)
        return g

    def edge_distance(
        self, points: np.ndarray, starts: np.ndarray, ends: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # phi has a kink where a component of point - q(t) is zero.
        edges = ends - starts
        gaps = points[:, None] - starts
        return _best_kink(self, gaps, edges, _ratio(gaps, edges))


class SupNorm(Norm):
    unit_ball_volume = 8.0  # the cube

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        return np.abs(vector).max(axis=-1)

    def dual(self, n: np.ndarray) -> np.ndarray:
        return np.abs(n).sum(axis=-1)

    def dual_vector(self, n: np.ndarray) -> np.ndarray:
        return np.sign(n)

    def gradient(self, y: np.ndarray) -> np.ndarray:
        return _largest_sign(y)

    def edge_gradient(
        self, offsets: np.ndarray, edges: np.ndarray, along: np.ndarray
    ) -> np.ndarray:
        # The nearest point is often at a kink, where several components of the offset are largest. The gradient can be
        # any mix of their signed unit vectors.
        g = self.gradient(offsets)

        # Inside an edge: the mix of two of them that makes g . edge = 0.
        order = np.argsort(-np.abs(offsets), axis=-1)[:, :2]
        size = np.abs(np.take_along_axis(offsets, order, axis=-1))
        sign = np.sign(np.take_along_axis(offsets, order, axis=-1))
        a, b = (sign * np.take_along_axis(edges, order, axis=-1)).T
        share = np.clip(_ratio(b, b - a), 0.0, 1.0)
        kink = (size[:, 0] - size[:, 1] <= KINK * size[:, 0]) & (along > KINK) & (along < 1 - KINK)
        rows = np.flatnonzero(kink & (a != b))
        g[rows] = 0.0
        g[rows, order[rows, 0]] = share[rows] * sign[rows, 0]
        g[rows, order[rows, 1]] = (1 - share[rows]) * sign[rows, 1]

        # At an end: the one that makes g . edge smallest at the start, and largest at the end.
        largest = np.abs(offsets) >= (1 - KINK) * np.abs(offsets).max(axis=-1, keepdims=True)
        for at_end, way in ((along <= KINK, -1.0), (along >= 1 - KINK, 1.0)):
            score = np.where(largest, way * np.sign(offsets) * edges, -np.inf)
            best = np.zeros(offsets.shape)
            k = score.argmax(axis=-1)[:, None]
            np.put_along_axis(best, k, np.sign(np.take_along_axis(offsets, k, axis=-1)), axis=-1)
            g = np.where(at_end[:, None], best, g)
        return g

    def edge_distance(
        self, points: np.ndarray, starts: np.ndarray, ends: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # phi has a kink where two components of point - q(t) are equal in size, with equal or opposite signs.
        edges = ends - starts
        gaps = points[:, None] - starts
        m, n = [0, 0, 1], [1, 2, 2]
        same = _ratio(gaps[..., m] - gaps[..., n], edges[:, m] - edges[:, n])
        opposite = _ratio(gaps[..., m] + gaps[..., n], edges[:, m] + edges[:, n])
        return _best_kink(self, gaps, edges, np.concatenate([same, opposite], axis=-1))
