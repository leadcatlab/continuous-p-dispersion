"""
Optimality certificates: Gurobi on the l2 program in a convex container, for one hour, started from our best
configuration in the sweep. Its proven upper bound shows how far from optimal that can be.

    python -m tsgo.experiments.certify CONTAINER P
"""

import json
import sys

import numpy as np

from tsgo.experiments.baselines import gurobi_model
from tsgo.experiments.cells import OUT, SEEDS, Run, load_container, run_file, write_atomically

SECONDS = 3600.0
CELLS = [(name, p) for name in ('cube', 'tetrahedron') for p in (*range(1, 11), 20)]


def certify(name: str, p: int) -> None:
    path = OUT / 'certificates' / f'{name}_p{p}.json'
    if path.exists():
        return
    best, points = 0.0, None
    for seed in range(SEEDS):
        file = run_file(Run(name, 'EUCLIDEAN', p, seed))
        if file.exists():
            found = np.load(file)
            if float(found['D']) > best:
                best, points = float(found['D']), found['X']
    if points is None:
        raise RuntimeError(f'No sweep result for {name} p={p}.')

    model, centers, radius = gurobi_model(load_container(name), p)
    model.Params.TimeLimit = SECONDS
    model.Params.Threads = 1
    model.Params.MIPGap = 1e-6
    for i, point in enumerate(points[np.argsort(points[:, 0])]):  # in the model's order
        for k in range(3):
            centers[i, k].Start = float(point[k])
    model.optimize()
    bound = float(model.ObjBound)
    row = {
        'container': name,
        'p': p,
        'status': int(model.Status),
        'tsgo_best': best,
        'gurobi_incumbent': float(radius.X) if model.SolCount else None,
        'gurobi_bound': bound,
        'gap_tsgo_to_bound': (bound - best) / bound,
        'wall_s': float(model.Runtime),
    }
    write_atomically(path, lambda file: file.write(json.dumps(row).encode()))
    print(row, flush=True)


if __name__ == '__main__':
    certify(sys.argv[1], int(sys.argv[2]))
