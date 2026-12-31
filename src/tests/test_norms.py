"""
Tests for tsgo.norms. The closed forms of edge_distance are compared with the general one in Norm, and the general one
with a search over a fine grid of points on the edge.
"""

import numpy as np
import pytest

from tsgo.norms import Euclidean, Norm, SupNorm, Taxicab

# Turns a division by zero or an invalid value into a failure.
pytestmark = pytest.mark.filterwarnings('error')

ORDERS = {Euclidean: (2, 2), Taxicab: (1, np.inf), SupNorm: (np.inf, 1)}


@pytest.fixture(params=ORDERS, ids=lambda kind: kind.__name__)
def norm(request) -> Norm:
    return request.param()


@pytest.fixture
def vectors() -> np.ndarray:
    # Random vectors, and ones with zero components and ties.
    rng = np.random.default_rng(0)
    special = [[1, 0, 0], [0, -2, 0], [1, 1, 0], [-1, 1, -1], [3, -3, 1]]
    return np.concatenate([rng.normal(size=(200, 3)), special])


@pytest.fixture
def cases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Points and edges: random ones, edges along an axis or a diagonal (flat stretches of phi), and points that are on an
    edge or at one of its ends.
    """
    rng = np.random.default_rng(1)
    starts = rng.uniform(-1, 1, size=(25, 3))
    ends = rng.uniform(-1, 1, size=(25, 3))
    flat = np.array([[1, 0, 0], [0, 0, 2], [1, 1, 0], [1, -1, 0], [1, 1, 1]], dtype=float)
    starts = np.concatenate([starts, np.zeros((5, 3))])
    ends = np.concatenate([ends, flat])
    on_edges = starts + rng.uniform(size=(len(starts), 1)) * (ends - starts)
    points = np.concatenate([rng.uniform(-2, 2, size=(40, 3)), on_edges, starts[-6:], ends[-6:]])
    return points, starts, ends


def test_values(norm: Norm, vectors: np.ndarray) -> None:
    order, dual_order = ORDERS[type(norm)]
    np.testing.assert_allclose(norm(vectors), np.linalg.norm(vectors, ord=order, axis=-1))
    np.testing.assert_allclose(norm.dual(vectors), np.linalg.norm(vectors, ord=dual_order, axis=-1))


def test_dual_vector(norm: Norm, vectors: np.ndarray) -> None:
    unit = norm.dual_vector(vectors)
    np.testing.assert_allclose(norm(unit), 1)
    np.testing.assert_allclose((vectors * unit).sum(axis=-1), norm.dual(vectors))


def test_gradient(norm: Norm, vectors: np.ndarray) -> None:
    g = norm.gradient(vectors)
    np.testing.assert_allclose(norm.dual(g), 1)
    np.testing.assert_allclose((g * vectors).sum(axis=-1), norm(vectors))


def test_zero_vector(norm: Norm) -> None:
    zero = np.zeros((2, 3))
    np.testing.assert_array_equal(norm.gradient(zero), zero)
    np.testing.assert_array_equal(norm.dual_vector(zero), zero)


def test_edge_distance_closed_form_matches_general(norm: Norm, cases: tuple) -> None:
    points, starts, ends = cases
    along, distances = norm.edge_distance(points, starts, ends)
    general_along, general = Norm.edge_distance(norm, points, starts, ends)

    np.testing.assert_allclose(distances, general, atol=1e-12)
    # Where phi is flat the two may pick different points, so check that each one gives its distance.
    for times in (along, general_along):
        assert ((times >= 0) & (times <= 1)).all()
        nearest = starts + times[..., None] * (ends - starts)
        np.testing.assert_allclose(norm(points[:, None] - nearest), distances, atol=1e-12)


def test_edge_distance_general_matches_grid(norm: Norm, cases: tuple) -> None:
    points, starts, ends = cases
    times = np.linspace(0, 1, 2001)[:, None]
    _, distances = Norm.edge_distance(norm, points, starts, ends)

    for j, (start, end) in enumerate(zip(starts, ends, strict=True)):
        grid = norm(points[:, None] - (start + times * (end - start))).min(axis=1)
        assert (distances[:, j] <= grid + 1e-12).all()
        assert (distances[:, j] >= grid - np.abs(end - start).sum() / 2000).all()


@pytest.fixture
def planes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Points, and planes given by a normal and a point: random ones, and ones along the axes and diagonals. The last
    points are the points on the planes, which are at distance 0 from their own plane.
    """
    rng = np.random.default_rng(2)
    straight = [[1, 0, 0], [0, -3, 0], [1, 1, 0], [1, -1, 1]]
    normals = np.concatenate([rng.normal(size=(20, 3)), straight])
    vertices = rng.uniform(-1, 1, size=(len(normals), 3))
    points = np.concatenate([rng.uniform(-2, 2, size=(30, 3)), vertices])
    return points, normals, vertices


def test_plane_distance(norm: Norm, planes: tuple) -> None:
    points, normals, vertices = planes
    nearest, distances = norm.plane_distance(points, normals, vertices)

    np.testing.assert_allclose(((nearest - vertices) * normals).sum(axis=-1), 0, atol=1e-12)
    np.testing.assert_allclose(norm(points[:, None] - nearest), distances, atol=1e-12)
    np.testing.assert_allclose(np.diag(distances[30:]), 0, atol=1e-12)


def test_plane_distance_is_the_smallest(norm: Norm, planes: tuple) -> None:
    points, normals, vertices = planes
    nearest, distances = norm.plane_distance(points, normals, vertices)
    rng = np.random.default_rng(3)

    for k, normal in enumerate(normals):
        # Other points of the plane: steps from the nearest point at right angles to the normal, near and far.
        steps = np.cross(normal, rng.normal(size=(500, 3))) * rng.choice([1e-3, 1.0], size=(500, 1))
        others = nearest[:, k, None] + steps
        assert (norm(points[:, None] - others) >= distances[:, k, None] - 1e-12).all()


def test_plane_distance_does_not_depend_on_the_normal_length(norm: Norm, planes: tuple) -> None:
    points, normals, vertices = planes
    nearest, distances = norm.plane_distance(points, normals, vertices)
    scaled_nearest, scaled = norm.plane_distance(points, -7 * normals, vertices)

    np.testing.assert_allclose(scaled, distances, atol=1e-12)
    np.testing.assert_allclose(scaled_nearest, nearest, atol=1e-12)
