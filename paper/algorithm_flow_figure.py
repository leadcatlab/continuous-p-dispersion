"""
Draw the flow of the algorithm on the unit cube with p = 8 balls under the Euclidean norm.

(a) a random configuration at a fixed D, with balls that overlap or cross the wall;
(b) a configuration with E(X, D) = 0 at the same D, the job of the tabu search;
(c) the configuration after D is maximized, the job of SUMT.

The configurations are computed, not drawn by hand: (b) minimizes E(., D) from (a) with L-BFGS-B, and (c) minimizes
-D^2 + mu E(X, D) from (b) for mu = 10, 100, ..., 10^9. The cube's signed distance is written out here, so the script
does not need the solver.

    python paper/algorithm_flow_figure.py --out paper/figures/algorithm_flow.pdf
"""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.optimize import minimize

from tsgo.container import Container

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

P, D_START, SEED = 8, 0.17, 1
HALF = 0.5  # the cube is [-0.5, 0.5]^3
ELEV, AZIM = np.radians(22), np.radians(-58)


def signed_distance(X: np.ndarray) -> np.ndarray:
    """s_i(X) for the cube: the distance to the nearest face inside, minus the distance to the cube outside."""
    inside = np.all(np.abs(X) < HALF, axis=1)
    outside = np.linalg.norm(np.maximum(np.abs(X) - HALF, 0), axis=1)
    return np.where(inside, np.min(HALF - np.abs(X), axis=1), -outside)


def pair_distances(X: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(len(X), 1)
    return np.linalg.norm(X[i] - X[j], axis=1)


def energy(X: np.ndarray, D: float) -> float:
    return float(np.sum(np.maximum(0, 2 * D - pair_distances(X)) ** 2) + np.sum(np.maximum(0, D - signed_distance(X)) ** 2))  # fmt: skip


def radius(X: np.ndarray) -> float:
    """The radius the configuration achieves: the largest D with E(X, D) = 0."""
    return float(min(pair_distances(X).min() / 2, signed_distance(X).min()))


def violating(X: np.ndarray, D: float) -> np.ndarray:
    """Which balls overlap another ball or cross the wall."""
    bad = signed_distance(X) < D
    i, j = np.triu_indices(len(X), 1)
    close = pair_distances(X) < 2 * D
    bad[i[close]] = bad[j[close]] = True
    return bad


def penalty(z: np.ndarray, mu: float) -> float:
    """-D^2 + mu E(X, D), with z holding X and then D."""
    return -(z[-1] ** 2) + mu * energy(z[:-1].reshape(P, 3), z[-1])


def configurations() -> list[tuple[np.ndarray, float]]:
    cube = Container.from_json(
        Path(__file__).resolve().parents[1] / 'data' / 'containers' / 'cube.json'
    )
    start = cube.sample(P, np.random.default_rng(SEED))
    feasible = minimize(lambda x: energy(x.reshape(P, 3), D_START), start.ravel(), method='L-BFGS-B').x.reshape(P, 3)  # fmt: skip
    assert energy(feasible, D_START) < 1e-12
    z = np.append(feasible.ravel(), D_START)
    bounds = [(None, None)] * (3 * P) + [(0, None)]  # D >= 0, or -D^2 has no minimum
    for mu in 10.0 ** np.arange(1, 10):
        z = minimize(penalty, z, args=(mu,), method='L-BFGS-B', bounds=bounds).x  # fmt: skip
    final = z[:-1].reshape(P, 3)
    assert abs(radius(final) - 0.25) < 1e-3, radius(
        final
    )  # 8 balls of radius 1/4, one in each corner
    return [(start, D_START), (feasible, D_START), (final, radius(final))]


def rotation() -> np.ndarray:
    """Rows: the screen's right, the screen's up, and the direction toward the viewer."""
    toward = np.array([np.cos(ELEV) * np.cos(AZIM), np.cos(ELEV) * np.sin(AZIM), np.sin(ELEV)])
    right = np.array([-np.sin(AZIM), np.cos(AZIM), 0.0])
    return np.array([right, np.cross(toward, right), toward])


def draw(ax, X: np.ndarray, D: float, mark: bool) -> None:
    R = rotation()
    corners = np.array(list(product((-HALF, HALF), repeat=3)))
    edges = [
        (a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1
    ]
    # An edge is hidden when both faces through it face away from the viewer.
    hidden = [all(R[2] @ n < 0 for n in normals(corners[a], corners[b])) for a, b in edges]
    for (a, b), back in zip(edges, hidden, strict=True):
        if back:
            ax.plot(*(R[:2] @ corners[[a, b]].T), '--', color=INK, lw=0.6, dashes=(3, 2), zorder=1)
    bad = violating(X, D) if mark else np.zeros(len(X), bool)
    order = np.argsort(X @ R[2])  # far balls first
    for k, i in enumerate(order):
        center = R[:2] @ X[i]
        color = ACCENT if bad[i] else BALL
        z = 2 + 3 * k
        ax.add_patch(Circle(center, D, fc=color, ec='none', alpha=0.88, zorder=z))
        ax.add_patch(Circle(center + D * np.array([-0.28, 0.3]), 0.42 * D, fc='white', ec='none', alpha=0.28, zorder=z + 1))  # fmt: skip
        ax.add_patch(Circle(center, D, fc='none', ec=INK, lw=0.5, zorder=z + 2))
    for (a, b), back in zip(edges, hidden, strict=True):
        if not back:
            ax.plot(*(R[:2] @ corners[[a, b]].T), color=INK, lw=0.9, zorder=100)
    ax.set_aspect('equal')
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-0.74, 0.76)
    ax.axis('off')


def normals(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """The outward normals of the two cube faces through the edge from a to b."""
    axis = int(np.flatnonzero(a != b)[0])
    return [np.sign(a[k]) * np.eye(3)[k] for k in range(3) if k != axis]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/algorithm_flow.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    (start, d0), (feasible, _), (final, d_max) = configurations()
    fig = plt.figure(figsize=(6.244, 1.95))
    width, gap = 0.27, 0.095
    panels = [
        (start, d0, True, f'(a) random start, $D = {d0:.2f}$'),
        (feasible, d0, False, f'(b) feasible, $D = {d0:.2f}$'),
        (final, d_max, False, f'(c) $D$ maximized, $D = {d_max:.2f}$'),
    ]
    for k, (X, D, mark, title) in enumerate(panels):
        ax = fig.add_axes((k * (width + gap), 0.0, width, 0.87))
        draw(ax, X, D, mark)
        fig.text(k * (width + gap) + width / 2, 0.92, title, fontsize=TITLE, ha='center')
    for k, name in enumerate(('Tabu Search', 'SUMT')):
        left = (k + 1) * width + k * gap
        style = {'arrowstyle': '-|>', 'color': INK, 'lw': 1.1, 'mutation_scale': 9}
        fig.add_artist(plt.Annotation('', (left + gap - 0.006, 0.45), (left + 0.006, 0.45), xycoords='figure fraction', arrowprops=style))  # fmt: skip
        fig.text(left + gap / 2, 0.5, name, fontsize=TEXT, ha='center', va='bottom')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(
        f'wrote {out}: D from {d0} to {d_max:.4f}, {int(violating(start, d0).sum())} of {P} balls violate at the start'
    )


if __name__ == '__main__':
    main()
