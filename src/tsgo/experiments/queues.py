"""
The command lines of the cluster jobs, one per line, written to jobs/v3/<name>.queue:

    python -m tsgo.experiments.queues sweep    # every sweep run
    python -m tsgo.experiments.queues bench    # every trial of the comparison, longest budget first
    python -m tsgo.experiments.queues topup    # more seeds where the sweep fell short of an earlier record
"""

import sys

from tsgo.experiments.cells import (
    BENCH_SEEDS,
    ROOT,
    TOPUP_SEEDS,
    Run,
    budgets,
    solvers,
    sweep_runs,
)
from tsgo.experiments.tables import stoyan_shortfall


def command(run: Run) -> str:
    return f'python -m tsgo.experiments.run {run.container} {run.metric} {run.p} {run.seed}'


def sweep() -> list[str]:
    return [command(run) for run in sweep_runs()]


def bench() -> list[str]:
    return [
        f'python -m tsgo.experiments.baselines {solver} {c} {m} {p} {seed} {budget:.1f}'
        for c, m, p, budget in budgets()
        for seed in range(BENCH_SEEDS)
        for solver in solvers(c, m)
    ]


def topup() -> list[str]:
    return [
        command(Run(container, metric, p, seed))
        for container, metric, counts in stoyan_shortfall()
        for p in counts
        for seed in TOPUP_SEEDS
    ]


if __name__ == '__main__':
    name = sys.argv[1]
    lines = {'sweep': sweep, 'bench': bench, 'topup': topup}[name]()
    path = ROOT / 'jobs' / 'v3' / f'{name}.queue'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(line + '\n' for line in lines))
    print(f'[queues] {path}: {len(lines)} lines')
