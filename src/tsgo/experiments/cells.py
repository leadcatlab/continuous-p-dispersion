"""
What is run: the containers, metrics, values of p and seeds, and where the results go.
"""

import csv
import os
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

from tsgo.container import Container
from tsgo.norms import Euclidean, Norm, SupNorm, Taxicab

ROOT = Path(__file__).parents[3]
# Results of this version of the solver. The earlier results stay where they are, in supplement/.
OUT = ROOT / 'supplement' / 'v3'
TRIALS = ROOT / 'jobs' / 'v3' / 'baseline'  # one JSON file per trial, not tracked

NORMS = {'EUCLIDEAN': Euclidean, 'TAXICAB': Taxicab, 'SUP_NORM': SupNorm}
FILES = {
    'cube': 'cube',
    'tetrahedron': 'tetrahedron',
    'h-box': 'h_box',
    'pointy-star': 'pointy_star',
    'cage': 'ribbed_cage',
    **{f'stoyan-yaskov-{i}': f'stoyan_yaskov_{i}' for i in range(1, 9)},
}

MAIN = ('cube', 'tetrahedron', 'h-box', 'pointy-star', 'cage')
MAIN_P = (*range(1, 11), 20, 30, 40, 50, 100)
EXTRA_P = {'cube': (27, 64), 'tetrahedron': (35, 56, 84)}
SEEDS = 20
# Stoyan and Yaskov (2013): the published number of spheres of radius 1 in each of their containers, and the four above.
PUBLISHED = {1: 93, 2: 91, 3: 86, 4: 81, 5: 79, 6: 30, 7: 58, 8: 73}
# Containers where all of those fitted under l2, so more were tried.
BEYOND = {1: (98, 99, 100), 8: (78, 79, 80, 81, 82, 83)}
STOYAN_SEEDS = 10
TOPUP_SEEDS = range(10, 74)  # more seeds for the counts that fall short of an earlier record

BENCH_P = (10, 20, 40)
BENCH_SEEDS = 10
CONVEX = ('cube', 'tetrahedron')


class Run(NamedTuple):
    container: str
    metric: str
    p: int
    seed: int


def sweep_runs() -> list[Run]:
    """
    Every run of the sweep, the slowest first as far as p and the container tell.
    """
    runs = [
        Run(c, m, p, s)
        for c in MAIN
        for m in NORMS
        for p in (*MAIN_P, *EXTRA_P.get(c, ()))
        for s in range(SEEDS)
    ]
    runs += [Run('h-box', 'SUP_NORM', 56, s) for s in range(SEEDS)]
    runs += [
        Run(f'stoyan-yaskov-{i}', m, p, s)
        for i, first in PUBLISHED.items()
        for m in NORMS
        for p in range(first, first + 5)
        for s in range(STOYAN_SEEDS)
    ]
    runs += [
        Run(f'stoyan-yaskov-{i}', 'EUCLIDEAN', p, s)
        for i, counts in BEYOND.items()
        for p in counts
        for s in range(STOYAN_SEEDS)
    ]
    weight = {'cage': 3, 'pointy-star': 2}
    return sorted(runs, key=lambda r: -r.p * weight.get(r.container, 1))


def load_container(name: str) -> Container:
    return Container.from_json(ROOT / 'data' / 'containers' / f'{FILES[name]}.json')


def make_norm(metric: str) -> Norm:
    return NORMS[metric]()


def run_file(run: Run) -> Path:
    return OUT / 'runs' / run.container / run.metric.lower() / f'p{run.p}' / f'seed{run.seed}.npz'


def trial_file(solver: str, run: Run) -> Path:
    return TRIALS / solver / f'{run.container}_{run.metric}_p{run.p}_s{run.seed}.json'


def budgets() -> list[tuple[str, str, int, float]]:
    """
    The time budget in seconds of every cell of the comparison: the previous results' budgets, so that the comparison
    can run beside the sweep. The longest first.
    """
    with open(ROOT / 'supplement' / 'benchmark' / 'budgets.csv') as file:
        rows = [
            (r['container'], r['metric'], int(r['p']), float(r['budget_s']))
            for r in csv.DictReader(file)
        ]
    return sorted(rows, key=lambda r: -r[3])


def solvers(container: str, metric: str) -> list[str]:
    # The Gurobi model is the l2 program in a convex container.
    with_gurobi = container in CONVEX and metric == 'EUCLIDEAN'
    return ['tsgo', 'ipopt', 'slsqp', *(['gurobi'] if with_gurobi else [])]


def commit() -> str:
    found = subprocess.run(
        ['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True
    )
    return found.stdout.strip() or 'unknown'


def write_atomically(path: Path, write) -> None:
    """
    Call write(file) on a temporary file and then rename it, so that a file that exists is a finished one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    with os.fdopen(handle, 'wb') as file:
        write(file)
    os.replace(temporary, path)
