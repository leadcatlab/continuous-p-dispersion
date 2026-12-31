"""
Gather the results into tables, write the best configuration of every cell, and check those with
supplement/verify_packing.py, which shares no code with the solver.

    python -m tsgo.experiments.tables

It can be run at any time, also on an unfinished sweep. Everything goes to supplement/v3/.
"""

import csv
import gzip
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from tsgo.experiments.cells import (
    BENCH_SEEDS,
    OUT,
    PUBLISHED,
    ROOT,
    TRIALS,
    Run,
    budgets,
    commit,
    run_file,
    solvers,
    sweep_runs,
)

FITS = 1 - 1e-9  # a count fits when the radius is 1, up to the reporting margin


def rows() -> pd.DataFrame:
    """
    The table rows of all finished sweep runs.
    """
    found = [
        json.loads(str(np.load(f)['row'])) for f in sorted((OUT / 'runs').glob('*/*/*/seed*.npz'))
    ]
    return pd.DataFrame(found)


def earlier_records() -> dict[tuple[str, str], int]:
    """
    The most spheres of radius 1 that the previous results fitted, for every Stoyan and Yaskov container and metric.
    """
    records: dict[tuple[str, str], int] = {}
    for name in ('stoyan_yaskov', 'stoyan_yaskov_ext', 'stoyan_yaskov_extra'):
        with open(ROOT / 'supplement' / 'tables' / f'{name}.csv') as file:
            for row in csv.DictReader(file, skipinitialspace=True):
                row = {key.strip(): value.strip() for key, value in row.items() if key}
                if float(row['D']) >= FITS:
                    key = (row['container'], row['metric'])
                    records[key] = max(records.get(key, 0), int(row['p']))
    return records


def stoyan_counts() -> pd.DataFrame:
    """
    For every Stoyan and Yaskov container and metric with an earlier record: that record, and the most that fit now.
    """
    table = rows()
    found = []
    for (container, metric), earlier in sorted(earlier_records().items()):
        now = 0
        if len(table):
            fits = table[
                (table.container == container) & (table.metric == metric) & (table.D >= FITS)
            ]
            now = int(fits.p.max()) if len(fits) else 0
        published = PUBLISHED[int(container.rsplit('-', 1)[1])] if metric == 'EUCLIDEAN' else None
        found.append(
            {
                'container': container,
                'metric': metric,
                'published': published,
                'earlier': earlier,
                'now': now,
            }
        )
    return pd.DataFrame(found)


def stoyan_shortfall() -> list[tuple[str, str, range]]:
    """
    The counts that the previous results fitted and these did not: (container, metric, counts).
    """
    short = []
    for row in stoyan_counts().itertuples():
        first = PUBLISHED[int(row.container.rsplit('-', 1)[1])]
        if row.now < row.earlier:
            short.append(
                (row.container, row.metric, range(max(row.now + 1, first), row.earlier + 1))
            )
    return short


def write_configurations(table: pd.DataFrame) -> None:
    best = table[table.feasible].sort_values(['D', 'seed'], ascending=[False, True])
    for row in best.drop_duplicates(['container', 'metric', 'p']).itertuples():
        points = np.load(run_file(Run(row.container, row.metric, row.p, row.seed)))['X']
        geometry = 'ribbed_cage' if row.container == 'cage' else row.container.replace('-', '_')
        lines = [
            f'# container: {row.container}',
            f'# geometry: ../../../../containers/{geometry}.json',
            f'# metric: {row.metric}',
            f'# p: {row.p}',
            f'# radius: {float(row.D)!r}',
            f'# source: seed {row.seed}, commit {row.git_commit}',
            'i,x,y,z',
            *(f'{i},' + ','.join(repr(float(v)) for v in x) for i, x in enumerate(points)),
        ]
        path = OUT / 'configurations' / row.container / row.metric.lower() / f'p{row.p}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n')


def trial_tables(folder) -> None:
    found = [json.loads(f.read_text()) for f in sorted(TRIALS.glob('*/*.json'))]
    if not found:
        return
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / 'trials.json.gz', 'wt') as file:
        json.dump(found, file)
    keys = ['container', 'metric', 'p', 'seed', 'solver', 'budget', 'best', 'starts', 'wall']
    table = pd.DataFrame(found)[keys]
    table.to_csv(folder / 'trials.csv', index=False)
    cells = table.groupby(['container', 'metric', 'p', 'solver']).best.agg(
        ['count', 'max', 'median']
    )
    cells.to_csv(folder / 'cells.csv')
    # Wins, ties and losses of TSGO by best radius over the seeds, ties within 1e-6 relative.
    best = table.groupby(['container', 'metric', 'p', 'solver']).best.max().unstack('solver')
    print('TSGO against, by best of the seeds (wins, ties, losses):')
    for other in [s for s in ('ipopt', 'slsqp', 'gurobi') if s in best and 'tsgo' in best]:
        pair = best[['tsgo', other]].dropna()
        gap = (pair.tsgo - pair[other]) / pair[[other, 'tsgo']].max(axis=1)
        print(
            f'  {other:7s} {(gap > 1e-6).sum():3d} {(gap.abs() <= 1e-6).sum():3d} {(gap < -1e-6).sum():3d}'
        )


def main() -> None:
    table = rows()
    if not len(table):
        sys.exit('No finished runs.')
    tables = OUT / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    (OUT / 'COMMIT').write_text(commit() + '\n')

    stoyan = table.container.str.startswith('stoyan')
    hbox = (table.container == 'h-box') & (table.metric == 'SUP_NORM') & (table.p == 56)
    order = ['container', 'metric', 'p', 'seed']
    table[~stoyan & ~hbox].sort_values(order).to_csv(tables / 'sweep.csv', index=False)
    table[hbox].sort_values(order).to_csv(tables / 'hbox_sup_56.csv', index=False)
    table[stoyan].sort_values(order).to_csv(tables / 'stoyan_yaskov.csv', index=False)
    summary = table.groupby(['container', 'metric', 'p']).agg(
        n_runs=('D', 'size'),
        D_best=('D', 'max'),
        D_median=('D', 'median'),
        D_min=('D', 'min'),
        t_median=('wall_time_s', 'median'),
        t_max=('wall_time_s', 'max'),
    )
    summary.to_csv(tables / 'summary.csv')

    counts = stoyan_counts()
    counts.to_csv(tables / 'stoyan_yaskov_records.csv', index=False)
    print(counts.to_string(index=False))

    write_configurations(table)
    check = subprocess.run(
        [
            sys.executable,
            str(ROOT / 'supplement' / 'verify_packing.py'),
            str(OUT / 'configurations'),
        ],
        capture_output=True,
        text=True,
    )
    (tables / 'verification.txt').write_text(check.stdout + check.stderr)
    print(check.stdout.strip().splitlines()[-1] if check.stdout.strip() else check.stderr[-500:])

    trial_tables(OUT / 'benchmark')
    certificates = [
        json.loads(f.read_text()) for f in sorted((OUT / 'certificates').glob('*.json'))
    ]
    if certificates:
        pd.DataFrame(certificates).sort_values(['container', 'p']).to_csv(
            OUT / 'certificates' / 'gurobi.csv', index=False
        )

    expected = sweep_runs()
    missing = [r for r in expected if not run_file(r).exists()]
    print(
        f'[tables] sweep: {len(expected) - len(missing)} of {len(expected)} runs, {len(table)} run files in all'
    )
    (tables / 'missing.txt').write_text(''.join(f'{r}\n' for r in missing))
    wanted = sum(len(solvers(c, m)) for c, m, _, _ in budgets()) * BENCH_SEEDS
    print(f'[tables] comparison: {len(list(TRIALS.glob("*/*.json")))} of {wanted} trials')


if __name__ == '__main__':
    main()
