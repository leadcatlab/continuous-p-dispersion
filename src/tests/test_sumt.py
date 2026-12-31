"""
Tests for tsgo.sumt. The reference radii are optima in the unit cube, centered at the origin, that follow from the
geometry.
"""

from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tsgo.container import Container
from tsgo.energy import energy, largest_radius
from tsgo.norms import Euclidean, SupNorm, Taxicab
from tsgo.sumt import MARGIN, penalty, sumt
from tsgo.tabu import local_solve

DATA = Path(__file__).parents[2] / 'data' / 'containers'


@pytest.fixture(scope='module')
def cube() -> Container:
    return Container.from_json(DATA / 'cube.json')


@pytest.mark.parametrize(
    ('p', 'optimum'),
    [
        (1, 0.5),  # the inscribed ball
        (2, sqrt(3) / (2 + 2 * sqrt(3))),  # two balls on a space diagonal
        (8, 0.25),  # one ball in every corner
    ],
)
def test_reaches_the_optimum(cube: Container, p: int, optimum: float) -> None:
    norm = Euclidean()
    # A start near the optimum: the corners (for 2 balls, opposite ones) pulled a bit toward the center.
    corners = [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    start = 0.2 * np.array({1: [[0.1, 0, 0]], 2: [corners[0], corners[-1]], 8: corners}[p])
    start = start + np.random.default_rng(0).uniform(-0.02, 0.02, size=(p, 3))
    start, value = local_solve(start, 0.05, cube, norm)
    assert value < 1e-8

    _, radius = sumt(start, 0.05, cube, norm)

    assert radius == pytest.approx(optimum, abs=1e-6)
    assert radius <= optimum


@pytest.mark.parametrize('kind', [Euclidean, Taxicab, SupNorm])
def test_result_is_feasible_without_tolerance(cube: Container, kind) -> None:
    norm = kind()
    start, value = local_solve(cube.sample(10, np.random.default_rng(1)), 0.08, cube, norm)
    assert value < 1e-8
    kept = start.copy()

    points, radius = sumt(start, 0.08, cube, norm)

    np.testing.assert_array_equal(start, kept)
    assert radius > 0.08
    assert radius == largest_radius(points, cube, norm) * (1 - MARGIN)
    assert energy(points, radius, cube, norm).total == 0


def test_penalty_keeps_the_radius_from_being_negative(cube: Container) -> None:
    # All points outside, where E is still positive for a negative D, so only the bound stops D from going below 0.
    start = np.full((3, 3), 2.0)
    _, radius = penalty(start, 0.0, cube, Euclidean(), factor=1.0, iterations=1)
    assert radius >= 0


@pytest.mark.parametrize('seed', range(8))
def test_does_not_stall(cube: Container, seed: int) -> None:
    # Two balls from starts where a failing line search would stop SUMT short of the optimum.
    norm = Euclidean()
    start = np.array([[-0.2, -0.2, -0.2], [0.2, 0.2, 0.2]])
    start = start + np.random.default_rng(seed).uniform(-0.02, 0.02, size=(2, 3))
    start, _ = local_solve(start, 0.05, cube, norm)

    _, radius = sumt(start, 0.05, cube, norm)

    assert radius == pytest.approx(sqrt(3) / (2 + 2 * sqrt(3)), abs=1e-6)


@pytest.mark.parametrize('inside', [True, False])
def test_lowers_the_radius_while_infeasible(
    cube: Container, monkeypatch: pytest.MonkeyPatch, inside: bool
) -> None:
    # Penalty iterations and solves that change nothing, so the configuration stays infeasible.
    radii = []

    def unchanged(points, radius, *args):
        radii.append(radius)
        return points, radius

    monkeypatch.setattr('tsgo.sumt.penalty', unchanged)
    monkeypatch.setattr('tsgo.sumt.local_solve', lambda points, radius, *args: (points, 0.0))
    # Two points that support a radius of 0.05, or none at all when one is outside.
    points = np.array([[0.0, 0, 0], [0.1, 0, 0] if inside else [2.0, 0, 0]])
    start = 0.6

    _, radius = sumt(points, start, cube, Euclidean())

    if inside:
        # The first attempt goes straight to the supported radius, and that is feasible.
        assert radii == [start, pytest.approx(0.05)]
        assert radius == pytest.approx(0.05)
    else:
        # Five attempts, each at 0.95 times the radius, and the last radius is returned.
        np.testing.assert_allclose(radii, start * 0.95 ** np.arange(6))
        assert radius == pytest.approx(start * 0.95**5)
