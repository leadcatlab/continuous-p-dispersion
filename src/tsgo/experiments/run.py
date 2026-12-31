"""
One run of the sweep:

    python -m tsgo.experiments.run CONTAINER METRIC P SEED

It writes one .npz file with the configuration, the radius and the table row. A run whose file exists is skipped, so an
interrupted sweep continues where it stopped.
"""

import json
import sys
from datetime import UTC, datetime
from time import perf_counter

import numpy as np

from tsgo.driver import global_search
from tsgo.experiments.cells import (
    Run,
    commit,
    load_container,
    make_norm,
    run_file,
    write_atomically,
)


def run_one(run: Run) -> None:
    path = run_file(run)
    if path.exists():
        print(f'{run} already done', flush=True)
        return
    container, norm = load_container(run.container), make_norm(run.metric)
    trace: list[tuple[float, float]] = []  # (seconds, D*) after every iteration

    start = perf_counter()
    result = global_search(
        container,
        run.p,
        norm,
        run.seed,
        on_iteration=lambda _, radius: trace.append((perf_counter() - start, radius)),
    )
    wall = perf_counter() - start

    row = {
        'run_id': f'{run.container}_{run.metric.lower()}_p{run.p}_s{run.seed}',
        **run._asdict(),
        'D': result.radius if result else 0.0,
        'D_unpolished': result.unpolished_radius if result else 0.0,
        'feasible': result is not None,
        'wall_time_s': round(wall, 3),
        'iterations': result.iterations if result else 0,
        'git_commit': commit(),
        'timestamp': datetime.now(UTC).isoformat(timespec='seconds'),
    }
    points = result.points if result else np.empty((0, 3))
    write_atomically(
        path,
        lambda file: np.savez_compressed(
            file, X=points, D=row['D'], trace=np.array(trace).reshape(-1, 2), row=json.dumps(row)
        ),
    )
    print(f'{row["run_id"]} D={row["D"]:.10f} wall={wall:.0f}s', flush=True)


if __name__ == '__main__':
    container, metric, p, seed = sys.argv[1:5]
    run_one(Run(container, metric, int(p), int(seed)))
