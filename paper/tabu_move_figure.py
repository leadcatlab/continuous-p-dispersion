"""
Draw one tabu search move with Q = 2 in an E-shaped container in the plane, under the Euclidean norm.

(a) a local minimum of E at a fixed D with E > 0: the two points of highest energy, the two vacancy sites of lowest
    energy, and the Q x Q = 4 candidate moves; the move taken is the one with the lowest E after L-BFGS-B;
(b) the move taken, before L-BFGS-B;
(c) after L-BFGS-B.

Everything is computed, as the solver would: L-BFGS-B from a random start, E_i, V(v) on 10p random sites, and an
L-BFGS-B run after each candidate move.

    python paper/tabu_move_figure.py --out paper/figures/tabu_move.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path as MplPath
from scipy.optimize import minimize

LIGHT, BALL, INK = '#9bb7f5', '#4169e1', '#222222'
FIRST, SECOND = '#e03131', '#ffa94d'  # highest and second highest energy
SITE, SITE2 = '#2f9e44', '#8ce99a'  # lowest and second lowest vacancy energy
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

P, D, SEED, Q, EPS = 14, 0.32, 15, 2, 1e-8
# An E: a spine on the left and three arms to the right, counterclockwise.
RING = np.array(
    [
        (0, 0),
        (3, 0),
        (3, 0.8),
        (1.1, 0.8),
        (1.1, 1.4),
        (3, 1.4),
        (3, 2.2),
        (1.1, 2.2),
        (1.1, 2.8),
        (3, 2.8),
        (3, 3.6),
        (0, 3.6),
    ],
    dtype=float,
)
SHAPE = MplPath(np.vstack([RING, RING[:1]]), closed=True)
STARTS, ENDS = RING, np.roll(RING, -1, axis=0)


def signed_distance(points: np.ndarray) -> np.ndarray:
    """The distance to the nearest edge, negative outside the container."""
    points = np.atleast_2d(points)
    edge = ENDS - STARTS
    t = np.clip(
        np.einsum('pek,ek->pe', points[:, None] - STARTS, edge) / np.sum(edge**2, axis=1), 0, 1
    )
    distance = np.linalg.norm(points[:, None] - (STARTS + t[..., None] * edge), axis=2).min(axis=1)
    inside = SHAPE.contains_points(points) & (distance > 0)
    return np.where(inside, distance, -distance)


def boundary(points: np.ndarray) -> np.ndarray:
    return np.maximum(0, D - signed_distance(points)) ** 2


def energy(X: np.ndarray) -> float:
    i, j = np.triu_indices(len(X), 1)
    return float(
        np.sum(np.maximum(0, 2 * D - np.linalg.norm(X[i] - X[j], axis=1)) ** 2) + boundary(X).sum()
    )


def point_energies(X: np.ndarray) -> np.ndarray:
    """E_i: the overlaps of ball i with every other ball, plus its own boundary term."""
    r = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(r, np.inf)
    return np.sum(np.maximum(0, 2 * D - r) ** 2, axis=1) + boundary(X)


def vacancy_energies(sites: np.ndarray, X: np.ndarray) -> np.ndarray:
    """V(v): the energy a ball centered at each site would have."""
    r = np.linalg.norm(sites[:, None] - X[None], axis=2)
    return np.sum(np.maximum(0, 2 * D - r) ** 2, axis=1) + boundary(sites)


def sample(n: int, rng: np.random.Generator) -> np.ndarray:
    points = []
    while len(points) < n:
        point = rng.uniform(RING.min(axis=0), RING.max(axis=0))
        if SHAPE.contains_point(point):
            points.append(point)
    return np.array(points)


def local_minimum(X: np.ndarray) -> np.ndarray:
    return minimize(lambda x: energy(x.reshape(-1, 2)), X.ravel(), method='L-BFGS-B').x.reshape(
        -1, 2
    )


def search() -> dict:
    rng = np.random.default_rng(SEED)
    X = local_minimum(sample(P, rng))
    assert energy(X) > EPS, 'the start must be stuck'
    high = np.argsort(-point_energies(X))[:Q]
    sites = sample(10 * P, rng)
    sites = sites[np.argsort(vacancy_energies(sites, X))[:Q]]
    moves = {}
    for i in high:
        for k, site in enumerate(sites):
            Y = X.copy()
            Y[i] = site
            moves[int(i), k] = (Y, local_minimum(Y))
    taken = min(moves, key=lambda m: energy(moves[m][1]))
    assert energy(moves[taken][1]) < EPS
    return {'X': X, 'high': [int(i) for i in high], 'sites': sites, 'moves': moves, 'taken': taken}


def container(ax) -> None:
    ax.add_patch(Polygon(RING, closed=True, fc='#eef2fd', ec=INK, lw=1.1, zorder=0))
    ax.set_aspect('equal')
    ax.set_xlim(-0.12, 3.42)
    ax.set_ylim(-0.1, 3.98)
    ax.axis('off')


def balls(ax, X: np.ndarray, colors: dict[int, str]) -> None:
    for i, c in enumerate(X):
        fill = colors.get(i, LIGHT)
        ax.add_patch(
            Circle(c, D, fc=fill, ec=INK if i in colors else BALL, lw=0.8, alpha=0.85, zorder=2)
        )
        ax.plot(*c, 'o', ms=1.6, color=INK, zorder=3)


def site(ax, v: np.ndarray, color: str) -> None:
    ax.add_patch(Circle(v, D, fc='none', ec=color, lw=1.3, ls=(0, (3, 2)), zorder=4))
    ax.plot(*v, 'X', ms=5, color=color, mec=INK, mew=0.4, zorder=5)


def label(value: float) -> str:
    if value < EPS:
        return r'$E < \epsilon$'
    mantissa, exponent = f'{value:.1e}'.split('e')
    return rf'$E = {mantissa} \times 10^{{{int(exponent)}}}$'


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/tabu_move.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    s = search()
    X, high, sites, moves, taken = s['X'], s['high'], s['sites'], s['moves'], s['taken']
    marks = {high[0]: FIRST, high[1]: SECOND}
    fig, axes = plt.subplots(1, 3, figsize=(6.244, 3.05))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.91, bottom=0.15, wspace=0.04)

    a, b, c = axes
    container(a)
    balls(a, X, marks)
    for k, color in enumerate((SITE, SITE2)):
        site(a, sites[k], color)
    for i, k in moves:
        chosen = (i, k) == taken
        style = {
            'arrowstyle': '-|>',
            'color': INK if chosen else '#888888',
            'lw': 1.6 if chosen else 0.8,
            'ls': '-' if chosen else (0, (3, 2)),
            'shrinkA': 3,
            'shrinkB': 4,
            'mutation_scale': 8,
            'connectionstyle': 'arc3,rad=0.12',
        }
        a.annotate('', sites[k], X[i], arrowprops=style, zorder=6)
    a.set_title(f'(a) stuck: {label(energy(X))}', fontsize=TITLE)

    moved, settled = moves[taken]
    i, k = taken
    container(b)
    balls(b, moved, {i: FIRST})
    b.add_patch(Circle(X[i], D, fc='none', ec=FIRST, lw=1.0, ls=(0, (2, 2)), zorder=4))
    b.set_title(f'(b) move taken: {label(energy(moved))}', fontsize=TITLE)

    container(c)
    balls(c, settled, {i: FIRST})
    c.set_title(f'(c) after L-BFGS-B: {label(energy(settled))}', fontsize=TITLE)

    def handle(color, marker='o', ms=7):
        return Line2D([], [], ls='', marker=marker, ms=ms, mfc=color, mec=INK, mew=0.5)

    legend = [
        (handle(FIRST), 'highest $E_i$'),
        (handle(SECOND), 'second highest $E_i$'),
        (handle(SITE, 'X', 6), 'lowest $V(v)$'),
        (handle(SITE2, 'X', 6), 'second lowest $V(v)$'),
        (Line2D([], [], color=INK, lw=1.6), 'move taken'),
        (Line2D([], [], color='#888888', lw=0.8, ls=(0, (3, 2))), 'other moves'),
    ]
    fig.legend(*zip(*legend, strict=True), loc='lower center', ncol=3, frameon=False, fontsize=TEXT - 0.5, handletextpad=0.3, columnspacing=1.6)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    after = {m: energy(v[1]) for m, v in moves.items()}
    print(f'wrote {out}: E = {energy(X):.3e}; after each move: {after}; taken {taken}')


if __name__ == '__main__':
    main()
