"""
Tests for tsgo.energy. E is compared with a plain loop over pairs and points, and its derivatives with finite
differences.
"""

from pathlib import Path

import numpy as np
import pytest

from tsgo.boundary import signed_distance
from tsgo.container import Container
from tsgo.energy import energy, largest_radius, vacancy_energy
from tsgo.norms import Euclidean, SupNorm, Taxicab

DATA = Path(__file__).parents[2] / 'data' / 'containers'
# A convex one, one with tilted faces, one that is not convex and one with holes.
NAMES = ['cube', 'tetrahedron', 'h_box', 'ribbed_cage']


@pytest.fixture(scope='module', params=NAMES)
def container(request) -> Container:
    return Container.from_json(DATA / f'{request.param}.json')


@pytest.fixture(params=[Euclidean, Taxicab, SupNorm], ids=lambda kind: kind.__name__)
def norm(request):
    return request.param()


@pytest.fixture
def configuration(container: Container) -> tuple[np.ndarray, float]:
    # 12 points inside and 3 possibly outside, with a radius large enough that balls overlap.
    rng = np.random.default_rng(0)
    vertices = np.concatenate([face.edges[0] for face in container.faces])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = (high - low).max()
    outside = rng.uniform(low - 0.1 * size, high + 0.1 * size, size=(3, 3))
    return np.concatenate([container.sample(12, rng), outside]), 0.15 * size


def test_energy_matches_a_loop(container: Container, norm, configuration: tuple) -> None:
    points, radius = configuration
    s = signed_distance(points, container, norm)[0]
    total, of_points = 0.0, np.zeros(len(points))
    for i in range(len(points)):
        boundary = max(0.0, radius - s[i]) ** 2
        total += boundary
        of_points[i] += boundary
        for j in range(i + 1, len(points)):
            pair = max(0.0, 2 * radius - norm(points[i] - points[j])) ** 2
            total += pair
            of_points[i] += pair
            of_points[j] += pair

    result = energy(points, radius, container, norm)
    assert result.total == pytest.approx(total)
    np.testing.assert_allclose(result.of_points, of_points)


def test_gradient(container: Container, norm, configuration: tuple) -> None:
    points, radius = configuration
    result = energy(points, radius, container, norm)
    step = 1e-7

    slopes = np.empty_like(points)
    smooth = np.ones(points.shape, dtype=bool)
    for i in np.ndindex(points.shape):
        move = np.zeros_like(points)
        move[i] = step
        after = energy(points + move, radius, container, norm).total
        before = energy(points - move, radius, container, norm).total
        slopes[i] = (after - before) / (2 * step)
        smooth[i] = abs(after - 2 * result.total + before) / step < 1e-5

    assert smooth.mean() > 0.9
    np.testing.assert_allclose(result.gradient[smooth], slopes[smooth], atol=1e-5)


def test_radius_derivative(container: Container, norm, configuration: tuple) -> None:
    points, radius = configuration
    step = 1e-7
    after = energy(points, radius + step, container, norm).total
    before = energy(points, radius - step, container, norm).total

    derivative = energy(points, radius, container, norm).radius_derivative
    assert derivative == pytest.approx((after - before) / (2 * step), abs=1e-5)


def test_largest_radius_is_where_energy_starts(container: Container, norm) -> None:
    points = container.sample(8, np.random.default_rng(1))
    radius = largest_radius(points, container, norm)

    assert radius > 0
    assert energy(points, radius * (1 - 1e-9), container, norm).total == 0
    assert energy(points, radius * (1 + 1e-6), container, norm).total > 0


def test_vacancy_energy(container: Container, norm, configuration: tuple) -> None:
    points, radius = configuration
    sites = container.sample(5, np.random.default_rng(2))
    values = vacancy_energy(sites, points, radius, container, norm)

    # V(v) is the energy of a point added at v.
    for site, value in zip(sites, values, strict=True):
        added = energy(np.vstack([points, site]), radius, container, norm)
        assert value == pytest.approx(added.of_points[-1])


def test_one_point_and_coincident_points(container: Container, norm) -> None:
    point = container.sample(1, np.random.default_rng(3))
    s = signed_distance(point, container, norm)[0]
    assert largest_radius(point, container, norm) == pytest.approx(s[0])

    together = np.vstack([point, point])
    assert largest_radius(together, container, norm) == 0
    assert np.isfinite(energy(together, 0.1, container, norm).gradient).all()


def test_no_overlapping_pairs(container: Container, norm) -> None:
    points = container.sample(6, np.random.default_rng(4))
    radius = largest_radius(points, container, norm) * 0.5

    result = energy(points, radius, container, norm)
    assert result.total == 0
    np.testing.assert_array_equal(result.of_points, np.zeros(6))
    np.testing.assert_array_equal(result.gradient, np.zeros((6, 3)))
