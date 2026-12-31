"""
Tests for tsgo.experiments: the size of the sweep, the constrained program's derivatives, the comparison's trials and
the Stoyan and Yaskov records.
"""

import numpy as np
import pytest

from tsgo.experiments import baselines, cells, queues, tables
from tsgo.experiments.cells import Run


def test_sweep_grid() -> None:
    runs = cells.sweep_runs()
    assert len(runs) == len(set(runs)) == 6110
    assert len(queues.bench()) == 1410


@pytest.mark.parametrize('metric', list(cells.NORMS))
@pytest.mark.parametrize('name', ['cube', 'tetrahedron', 'h-box'])
def test_jacobian(name: str, metric: str) -> None:
    container = cells.load_container(name)
    program = baselines.Program(container, name, 4, cells.make_norm(metric))
    z = program.start(np.random.default_rng(0))
    z[-1] *= 1.1
    step = 1e-8
    slopes = np.stack(
        [
            (program.constraints(z + step * e) - program.constraints(z - step * e)) / (2 * step)
            for e in np.eye(program.n)
        ],
        axis=1,
    )
    jacobian = program.jacobian(z)
    assert jacobian.shape == (program.m, program.n)
    np.testing.assert_allclose(jacobian, slopes, atol=1e-4)


def test_slsqp_finds_two_balls_in_the_cube() -> None:
    found = baselines.multi_start('slsqp', Run('cube', 'EUCLIDEAN', 2, 0), 2.0)
    assert found['best'] == pytest.approx(np.sqrt(3) / (2 + 2 * np.sqrt(3)), abs=1e-6)


def test_tsgo_trial_stops_at_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('tsgo.tabu.PATIENCE', 2)
    found = baselines.tsgo_trial(Run('cube', 'EUCLIDEAN', 2, 0), 3.0)
    assert found['starts'] > 1 and found['best'] > 0.3
    radii = [radius for _, radius in found['trace']]
    assert radii == sorted(radii)


def test_earlier_records() -> None:
    records = tables.earlier_records()
    assert records['stoyan-yaskov-1', 'EUCLIDEAN'] == 97
    assert records['stoyan-yaskov-8', 'EUCLIDEAN'] == 81
