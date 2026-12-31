"""
Tests for tsgo.polish. The reference radii are optima in the unit cube that follow from the geometry.
"""

from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tsgo.container import Container
from tsgo.energy import energy, largest_radius
from tsgo.norms import Euclidean, SupNorm, Taxicab
from tsgo.polish import polish

DATA = Path(__file__).parents[2] / 'data' / 'containers'
NORMS = [Euclidean, Taxicab, SupNorm]


@pytest.fixture(scope='module')
def cube() -> Container:
    return Container.from_json(DATA / 'cube.json')


@pytest.mark.parametrize('kind', NORMS)
def test_edge_normals(kind) -> None:
    """
    The three conditions on h_ie, for random points and edges, and for points whose nearest point is an end.
    """
    norm = kind()
    rng = np.random.default_rng(0)
    starts = np.concatenate([rng.uniform(-1, 1, (40, 3)), np.zeros((4, 3))])
    ends = np.concatenate(
        [rng.uniform(-1, 1, (40, 3)), [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, -1, 0]]]
    )
    # Integer points, so that many are on a kink, as seen from the ends and from inside.
    points = np.concatenate(
        [rng.uniform(-2, 2, (60, 3)), rng.integers(-2, 3, (60, 3)).astype(float)]
    )
    along, distances = norm.edge_distance(points, starts, ends)

    point, edge = np.nonzero(distances > 1e-9)
    edges = ends[edge] - starts[edge]
    nearest = starts[edge] + along[point, edge][:, None] * edges
    offsets = points[point] - nearest
    h = norm.edge_gradient(offsets, edges, along[point, edge])

    np.testing.assert_allclose(norm.dual(h), 1, atol=1e-9)
    np.testing.assert_allclose((h * offsets).sum(axis=1), norm(offsets), atol=1e-7)
    for end in (starts[edge], ends[edge]):
        assert ((h * (end - nearest)).sum(axis=1) <= 1e-7).all()


@pytest.mark.parametrize(
    ('p', 'optimum'),
    [(1, 0.5), (2, sqrt(3) / (2 + 2 * sqrt(3))), (8, 0.25), (9, sqrt(3) / 2 / (2 + sqrt(3)))],
)
def test_reaches_the_optimum(cube: Container, p: int, optimum: float) -> None:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    start = {
        1: np.array([[0.2, -0.1, 0.3]]),
        2: corners[[0, -1]],
        8: corners,
        9: np.vstack([corners, [0, 0, 0]]),
    }[p]
    # The optimal arrangement, pulled toward the center and shaken.
    start = 0.45 * optimum / 0.5 * start + np.random.default_rng(0).uniform(-0.01, 0.01, (p, 3))

    _, radius = polish(start, cube, Euclidean())

    assert radius == pytest.approx(optimum, abs=1e-8)
    assert radius <= optimum


@pytest.mark.parametrize('kind', NORMS)
@pytest.mark.parametrize('name', ['cube', 'tetrahedron', 'h_box', 'ribbed_cage'])
def test_result_is_feasible_and_no_worse(name: str, kind) -> None:
    norm = kind()
    container = Container.from_json(DATA / f'{name}.json')
    start = container.sample(8, np.random.default_rng(1))
    kept = start.copy()
    before = largest_radius(start, container, norm)

    points, radius = polish(start, container, norm)

    np.testing.assert_array_equal(start, kept)
    assert radius > before
    assert radius == largest_radius(points, container, norm) * (1 - 1e-9)
    assert energy(points, radius, container, norm).total == 0


def test_needs_a_feasible_start(cube: Container) -> None:
    with pytest.raises(ValueError, match='all points inside'):
        polish(np.array([[2.0, 0, 0]]), cube, Euclidean())


def test_solver_failures(cube: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    # A solver that always fails only shrinks the region, down to its limit.
    regions = []
    monkeypatch.setattr(
        'tsgo.polish.linear_program', lambda points, radius, region, *args: regions.append(region)
    )
    start = cube.sample(3, np.random.default_rng(2))
    before = largest_radius(start, cube, Euclidean())

    points, radius = polish(start, cube, Euclidean())

    np.testing.assert_array_equal(points, start)
    assert radius == before * (1 - 1e-9)
    np.testing.assert_allclose(regions, 0.01 * before / 4.0 ** np.arange(len(regions)))
    assert regions[-1] / 4 < 1e-13 * before <= regions[-1]
