"""
Tests for tsgo.driver.
"""

from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tsgo.container import Container
from tsgo.driver import first_radii, global_search, inradius
from tsgo.energy import energy
from tsgo.norms import Euclidean, SupNorm, Taxicab

DATA = Path(__file__).parents[2] / 'data' / 'containers'
NORMS = [Euclidean, Taxicab, SupNorm]


@pytest.fixture(scope='module')
def cube() -> Container:
    return Container.from_json(DATA / 'cube.json')


@pytest.fixture
def short_tabu(monkeypatch: pytest.MonkeyPatch) -> None:
    # At a radius that is not feasible, as in every escape phase, tabu search runs all its steps. Two keep tests quick.
    monkeypatch.setattr('tsgo.tabu.PATIENCE', 2)


@pytest.mark.parametrize('kind', NORMS)
def test_inradius_of_the_cube(cube: Container, kind) -> None:
    # A rough estimate is enough: Nelder-Mead stops a little short at the kinks of s.
    assert 0.499 < inradius(cube, kind()) <= 0.5


def test_inradius_of_the_tetrahedron() -> None:
    tetrahedron = Container.from_json(DATA / 'tetrahedron.json')
    area = 0.0
    for face in tetrahedron.faces:
        a, b, c = np.array(face.vertices, dtype=float)
        area += np.linalg.norm(np.cross(b - a, c - a)) / 2
    # The inradius of a tetrahedron is 3 V / A.
    assert inradius(tetrahedron, Euclidean()) == pytest.approx(
        3 * tetrahedron.volume / area, rel=1e-2
    )


def test_first_radii() -> None:
    a = [1.7 ** (k / 2 - 1) for k in range(5)]
    assert first_radii(0) == [a[0]]
    assert first_radii(2) == pytest.approx([a[2], (a[1] + a[2]) / 2, a[1], (a[0] + a[1]) / 2, a[0]])
    assert first_radii(7) == first_radii(2)
    assert first_radii(4)[0] == a[4]


@pytest.mark.parametrize(('p', 'optimum'), [(1, 0.5), (2, sqrt(3) / (2 + 2 * sqrt(3))), (8, 0.25)])
def test_finds_the_optimum(cube: Container, short_tabu: None, p: int, optimum: float) -> None:
    result = global_search(cube, p, Euclidean(), run=2)

    assert result.radius == pytest.approx(optimum, abs=1e-6)
    assert result.radius <= optimum
    assert result.radius >= result.unpolished_radius
    assert energy(result.points, result.radius, cube, Euclidean()).total == 0


def test_same_run_same_result(cube: Container, short_tabu: None) -> None:
    first, second = (global_search(cube, 3, Euclidean(), run=3) for _ in range(2))
    np.testing.assert_array_equal(first.points, second.points)
    assert first[1:] == second[1:]


class Fake:
    """
    Replaces tabu search and SUMT. tabu_search returns its input with the given energy, and SUMT returns the next of
    the given radii with a configuration that is feasible, or with one that is not when the radius is None.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, radii: list, value: float = 0.0) -> None:
        self.radii, self.value = list(radii), value
        self.targets: list[tuple[str, float]] = []
        monkeypatch.setattr('tsgo.driver.tabu_search', self.tabu_search)
        monkeypatch.setattr('tsgo.driver.sumt', self.sumt)
        monkeypatch.setattr('tsgo.driver.inradius', lambda *args: 0.5)

    def tabu_search(self, points, radius, *args, **kwargs):
        self.targets.append(('tabu', radius))
        return points, self.value

    def sumt(self, points, radius, *args):
        self.targets.append(('sumt', radius))
        found = self.radii.pop(0) if self.radii else 0.0
        if found is None:
            return np.full_like(points, 2.0), 10.0  # outside, with a tempting radius
        return points, found


def test_infeasible_run(cube: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Fake(monkeypatch, [None] * 5)
    assert global_search(cube, 3, Euclidean(), run=2) is None
    assert len(fake.targets) == 10  # tabu search and SUMT for each of the five radii


def test_escape_and_stopping(cube: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    # p = 2 stops after 3 iterations without improvement. In the second iteration SUMT stays at D*, so it escapes, and
    # the escape improves. The later SUMT results fail, and must not be taken for their radius.
    fake = Fake(monkeypatch, [0.01, 0.01, 0.02] + [None] * 6)

    result = global_search(cube, 2, Euclidean(), run=0)

    assert result.unpolished_radius == 0.02
    assert result.iterations == 5  # the first, one with improvement, three without
    assert fake.targets[4] == ('tabu', pytest.approx(1.02 * 0.01))


def test_no_sumt_after_an_infeasible_tabu_search(
    cube: Container, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = Fake(monkeypatch, [0.01], value=1.0)
    result = global_search(cube, 2, Euclidean(), run=0)

    assert result.iterations == 4
    assert [name for name, _ in fake.targets] == ['tabu', 'sumt', 'tabu', 'tabu', 'tabu']


def test_time_limit(cube: Container) -> None:
    result = global_search(cube, 6, Euclidean(), run=1, time_limit=0)
    assert result.iterations == 1
