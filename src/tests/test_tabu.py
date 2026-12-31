"""
Tests for tsgo.tabu.
"""

from pathlib import Path

import numpy as np
import pytest

from tsgo.container import Container
from tsgo.energy import energy
from tsgo.norms import Euclidean, SupNorm, Taxicab
from tsgo.tabu import (
    TabuList,
    basin_hop,
    best_move,
    default_q,
    local_solve,
    move,
    tabu_search,
)

DATA = Path(__file__).parents[2] / 'data' / 'containers'


@pytest.fixture(scope='module')
def cube() -> Container:
    return Container.from_json(DATA / 'cube.json')


@pytest.fixture(params=[Euclidean, Taxicab, SupNorm], ids=lambda kind: kind.__name__)
def norm(request):
    return request.param()


def test_local_solve_reaches_feasibility(cube: Container, norm) -> None:
    # 4 balls of a small radius fit easily.
    start = cube.sample(4, np.random.default_rng(0))
    kept = start.copy()
    radius = 0.1 * np.ptp(cube.faces[0].edges[0])

    points, value = local_solve(start, radius, cube, norm)

    np.testing.assert_array_equal(start, kept)
    assert value < 1e-8
    assert value == pytest.approx(energy(points, radius, cube, norm).total)


def test_local_solve_does_not_raise_the_energy(cube: Container, norm) -> None:
    # Too many balls of too large a radius, so the energy stays positive.
    start = cube.sample(20, np.random.default_rng(1))
    radius = 0.3 * np.ptp(cube.faces[0].edges[0])

    _, value = local_solve(start, radius, cube, norm)

    assert 0 < value < energy(start, radius, cube, norm).total


def test_move_solves_from_the_moved_point(cube: Container, norm) -> None:
    rng = np.random.default_rng(2)
    start, site = cube.sample(6, rng), cube.sample(1, rng)[0]
    kept = start.copy()
    radius = 0.15 * np.ptp(cube.faces[0].edges[0])
    moved = start.copy()
    moved[3] = site

    points, value = move(start, 3, site, radius, cube, norm)

    expected_points, expected = local_solve(moved, radius, cube, norm)
    np.testing.assert_array_equal(start, kept)
    np.testing.assert_array_equal(points, expected_points)
    assert value == expected


def test_default_q() -> None:
    assert [default_q(p) for p in (2, 10, 40, 100, 1000)] == [3, 3, 4, 5, 7]


def test_tabu_list_tenure_and_length() -> None:
    tabu = TabuList(tenure=2, length=2)
    a, b, c = (0, (0, 0, 0)), (1, (0, 0, 0)), (0, (1, 0, 0))

    tabu.add(a, step=1)
    assert [tabu.forbids(a, step) for step in (2, 3, 4)] == [True, True, False]
    assert not tabu.forbids(b, 2)

    tabu.add(b, step=2)
    tabu.add(a, step=3)  # a is now the newest, so b is dropped first
    tabu.add(c, step=3)
    assert [tabu.forbids(key, 3) for key in (a, b, c)] == [True, False, True]


def test_best_move_respects_the_tabu_list(cube: Container) -> None:
    norm = Euclidean()
    rng = np.random.default_rng(3)
    points = cube.sample(8, rng)
    radius = 0.3 * np.ptp(cube.faces[0].edges[0])
    movers, sites = np.array([0, 1]), cube.sample(2, rng)

    def choose(tabu: TabuList, best_energy: float):
        return best_move(points, radius, cube, norm, movers, sites, tabu, 1, best_energy)

    free = choose(TabuList(), 0.0)
    values = [move(points, int(i), site, radius, cube, norm)[1] for i in movers for site in sites]
    assert free[1] == min(values)

    # Forbid the best move: another one is taken, unless the best one beats the best energy so far.
    tabu = TabuList()
    tabu.add(free[2], step=0)
    assert choose(tabu, 0.0)[2] != free[2]
    assert choose(tabu, np.inf)[2] == free[2]

    # With the reverse of every move forbidden, nothing is allowed.
    for i in movers:
        cell = tuple(int(c) for c in np.floor(points[i] / (radius / 20)))
        tabu.add((int(i), cell), step=0)
    assert choose(tabu, 0.0) is None


def test_basin_hop_does_not_raise_the_energy(cube: Container, norm) -> None:
    rng = np.random.default_rng(4)
    radius = 0.3 * np.ptp(cube.faces[0].edges[0])
    start, value = local_solve(cube.sample(10, rng), radius, cube, norm)

    points, hopped = basin_hop(start, radius, cube, norm, rng, hops=5)

    assert hopped <= value
    assert hopped == pytest.approx(energy(points, radius, cube, norm).total)


def test_tabu_search_gets_out_of_a_local_minimum(cube: Container) -> None:
    norm = Euclidean()
    start = cube.sample(8, np.random.default_rng(2))
    # A little under the optimum for 8 balls in a cube, which one solve from this start does not reach.
    radius = 0.249 * np.ptp(cube.faces[0].edges[0])
    assert local_solve(start, radius, cube, norm)[1] >= 1e-8

    points, value = tabu_search(start, radius, cube, norm, np.random.default_rng(1))

    assert value < 1e-8
    assert value == pytest.approx(energy(points, radius, cube, norm).total)


def test_tabu_search_stops(cube: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    norm = Euclidean()
    start = cube.sample(4, np.random.default_rng(0))
    radius = np.ptp(cube.faces[0].edges[0])  # 4 balls of this size do not fit
    solved, value = local_solve(start, radius, cube, norm)

    # Past the deadline there is no step, only the first solve.
    points, found = tabu_search(start, radius, cube, norm, np.random.default_rng(1), deadline=0)
    np.testing.assert_array_equal(points, solved)
    assert found == value

    # Without time limit it stops after PATIENCE steps without a new best energy.
    monkeypatch.setattr('tsgo.tabu.PATIENCE', 1)
    _, found = tabu_search(start, radius, cube, norm, np.random.default_rng(1), q=1)
    assert 1e-8 <= found <= value
