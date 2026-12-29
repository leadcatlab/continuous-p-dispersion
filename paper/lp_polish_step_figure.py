"""
Draw how one step of the linear programming polish works, in two dimensions.

(a) The pair constraint ||c_i - c_j|| >= 2t and its linearization at the current position of c_i. The disk of radius
    2t around c_j is what the true constraint forbids; the half-plane behind the tangent line is what the linear
    constraint forbids. The half-plane contains the disk, so a point the LP allows is always allowed.
(b) One LP step on five disks in the unit square. Every center may move within its trust box, all distances are
    replaced by their tangent planes, and the LP maximizes t. The trust boxes are drawn much larger than the solver's
    (delta = 0.01 D) so the motion is visible. One box is enlarged beside the square to mark its half-width delta and
    the farthest a center can move, gamma = delta * ||(1, 1)||, which is reached at a corner.

The step in (b) is computed, not drawn by hand.

    python paper/lp_polish_step_figure.py --out paper/figures/lp_polish_step.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, ConnectionPatch, Polygon, Rectangle
from scipy.optimize import linprog, minimize

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9

P, D_START, SEED, DELTA = 5, 0.17, 1, 0.045  # DELTA is exaggerated for the drawing


def radius(X: np.ndarray) -> float:
    """The largest D the configuration supports in the unit square [0, 1]^2."""
    i, j = np.triu_indices(len(X), 1)
    return float(min(np.linalg.norm(X[i] - X[j], axis=1).min() / 2, np.min(np.minimum(X, 1 - X))))


def energy(x: np.ndarray, D: float) -> float:
    X = x.reshape(P, 2)
    i, j = np.triu_indices(P, 1)
    pairs = np.maximum(0, 2 * D - np.linalg.norm(X[i] - X[j], axis=1))
    walls = np.maximum(0, D - np.minimum(X, 1 - X))
    return float(np.sum(pairs**2) + np.sum(walls**2))


def start() -> np.ndarray:
    """A feasible configuration that is not yet at a local maximum."""
    X = np.random.default_rng(SEED).uniform(0.2, 0.8, (P, 2))
    X = minimize(energy, X.ravel(), args=(D_START,), method='L-BFGS-B').x.reshape(P, 2)
    assert energy(X.ravel(), D_START) < 1e-12
    return X


def lp_step(X: np.ndarray, delta: float) -> tuple[np.ndarray, float]:
    """One step of the polish: maximize t subject to the linearized constraints inside the trust region."""
    D, gamma = radius(X), np.sqrt(2) * delta
    rows, rhs = [], []
    i, j = np.triu_indices(P, 1)
    for a, b in zip(i, j, strict=True):
        g = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])  # g . (c_a - c_b) >= 2t
        row = np.zeros(2 * P + 1)
        row[2 * a : 2 * a + 2], row[2 * b : 2 * b + 2], row[-1] = -g, g, 2
        rows.append(row)
        rhs.append(0.0)
    for a in range(P):
        for k in range(2):  # x_k >= t and 1 - x_k >= t are already linear
            for sign, b in ((-1.0, 0.0), (1.0, 1.0)):
                row = np.zeros(2 * P + 1)
                row[2 * a + k], row[-1] = sign, 1
                rows.append(row)
                rhs.append(b)
    cost = np.zeros(2 * P + 1)
    cost[-1] = -1
    bounds = [(x - delta, x + delta) for x in X.ravel()] + [(D, D + gamma)]
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method='highs')
    assert res.status == 0
    return res.x[:-1].reshape(P, 2), float(res.x[-1])


def panel_linearization(ax) -> None:
    cj, t = np.array([0.0, 0.0]), 0.5
    ci = np.array([1.15, 0.55])
    g = ci / np.linalg.norm(ci)
    foot = cj + 2 * t * g
    side = np.array([-g[1], g[0]])
    big = 6.0
    # The half-plane g . (x - c_j) < 2t that the linear constraint forbids.
    ax.add_patch(Polygon([foot + big * side, foot - big * side, foot - big * side - big * g, foot + big * side - big * g],
                         fc=LIGHT, ec='none', alpha=0.45, zorder=1))  # fmt: skip
    ax.add_patch(Circle(cj, 2 * t, fc=ACCENT, ec='none', alpha=0.28, zorder=2))
    ax.add_patch(Circle(cj, 2 * t, fc='none', ec=ACCENT, lw=1.0, zorder=3))
    ax.plot(*np.array([foot + 2.0 * side, foot - 2.0 * side]).T, color=BALL, lw=1.3, zorder=4)
    ax.annotate('', ci, ci - 0.55 * g, arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 0.9, 'mutation_scale': 8}, zorder=6)  # fmt: skip
    ax.text(*(ci - 0.33 * g + 0.11 * side), '$g$', fontsize=TEXT, ha='center', va='center')
    ax.plot(*cj, 'o', color=INK, ms=3, zorder=6)
    ax.plot(*ci, 'o', color=INK, ms=3, zorder=6)
    ax.text(cj[0] - 0.08, cj[1] - 0.1, r'$c_j^0$', fontsize=TEXT, ha='right', va='top')
    ax.text(ci[0] + 0.07, ci[1] + 0.02, r'$c_i^0$', fontsize=TEXT, ha='left', va='bottom')
    ax.text(-0.28, 0.32, r'$\|c_i - c_j\| < 2t$', fontsize=TEXT, ha='center', color=ACCENT)
    ax.text(
        *(foot - 1.15 * side + 0.08 * g),
        'tangent line',
        fontsize=TEXT,
        ha='left',
        va='center',
        color=BALL,
        rotation=np.degrees(np.arctan2(side[1], side[0])) + 180,
    )
    ax.text(-0.9, -1.45, r'$g \cdot (c_i - c_j) < 2t$', fontsize=TEXT, ha='left', color=BALL)
    ax.set_xlim(-1.4, 1.75)
    ax.set_ylim(-1.6, 1.35)
    ax.set_aspect('equal')
    ax.axis('off')


def panel_step(ax, X: np.ndarray, X_new: np.ndarray) -> tuple[float, float]:
    D, D_new = radius(X), radius(X_new)
    ax.add_patch(Rectangle((0, 0), 1, 1, fc='none', ec=INK, lw=0.9, zorder=1))
    for x, y in zip(X, X_new, strict=True):
        ax.add_patch(Rectangle(x - DELTA, 2 * DELTA, 2 * DELTA, fc='none', ec=ACCENT, lw=0.6, ls=(0, (2, 1.5)), zorder=5))  # fmt: skip
        ax.add_patch(Circle(x, D, fc='none', ec=BALL, lw=0.7, ls=(0, (3, 2)), zorder=3))
        ax.add_patch(Circle(y, D_new, fc=LIGHT, ec=INK, lw=0.5, alpha=0.75, zorder=2))
        if np.linalg.norm(y - x) > 1e-3:
            ax.annotate('', y, x, arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 0.5, 'mutation_scale': 4, 'shrinkA': 0, 'shrinkB': 0}, zorder=6)  # fmt: skip
        ax.plot(*x, 'o', color=INK, ms=1.0, zorder=6)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_aspect('equal')
    ax.axis('off')
    return D, D_new


def panel_zoom(ax, ax_main, x: np.ndarray, y: np.ndarray) -> None:
    """One trust box, enlarged: its half-width delta and the corner distance gamma."""
    d = DELTA
    ax.add_patch(
        Rectangle(x - d, 2 * d, 2 * d, fc='none', ec=ACCENT, lw=0.9, ls=(0, (3, 2)), zorder=2)
    )
    corner = x + np.array([d, d])
    edge = x + np.array([d, 0.0])
    ax.plot(*np.array([x, edge]).T, color=INK, lw=0.8, zorder=3)
    ax.plot(*np.array([x, corner]).T, color=INK, lw=0.8, ls=(0, (1, 1.2)), zorder=3)
    ax.text(
        *(x + np.array([0.5 * d, -0.13 * d])), r'$\delta$', fontsize=TEXT, ha='center', va='top'
    )
    ax.text(
        *(x + np.array([0.38 * d, 0.62 * d])), r'$\gamma$', fontsize=TEXT, ha='right', va='bottom'
    )
    ax.annotate('', y, x, arrowprops={'arrowstyle': '-|>', 'color': BALL, 'lw': 0.9, 'mutation_scale': 7, 'shrinkA': 0, 'shrinkB': 0}, zorder=4)  # fmt: skip
    ax.plot(*x, 'o', color=INK, ms=2.6, zorder=5)
    ax.text(
        *(x + np.array([-0.12 * d, -0.12 * d])), r'$c_i^0$', fontsize=TEXT, ha='right', va='top'
    )
    ax.set_xlim(x[0] - 1.25 * d, x[0] + 1.25 * d)
    ax.set_ylim(x[1] - 1.25 * d, x[1] + 1.25 * d)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.add_patch(
        Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc='none', ec='#999999', lw=0.6, zorder=1)
    )
    for sy, ay in ((1, 1.0), (-1, 0.0)):  # thin lines from the small box to the enlarged one
        line = ConnectionPatch(x + np.array([d, sy * d]), (0.0, ay), 'data', 'axes fraction', axesA=ax_main, axesB=ax,
                               color='#999999', lw=0.5)  # fmt: skip
        ax.figure.add_artist(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/lp_polish_step.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    X = start()
    X_new, t = lp_step(X, DELTA)
    assert radius(X_new) >= t - 1e-12, 'the linearization must be conservative'

    fig = plt.figure(figsize=(6.244, 2.55))
    ax = fig.add_axes((0.0, 0.0, 0.42, 0.86))
    panel_linearization(ax)
    fig.text(0.22, 0.92, '(a) a pair constraint and its linearization', fontsize=TITLE, ha='center')
    ax_main = fig.add_axes((0.45, 0.0, 0.36, 0.86))
    D, D_new = panel_step(ax_main, X, X_new)
    fig.text(
        0.63, 0.92, f'(b) one LP step, $D = {D:.3f} \\to {D_new:.3f}$', fontsize=TITLE, ha='center'
    )
    k = int(np.argmin(X[:, 1]))  # enlarge the lowest box, which has room beside it
    panel_zoom(fig.add_axes((0.835, 0.12, 0.16, 0.16 * 6.244 / 2.55)), ax_main, X[k], X_new[k])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}: D from {D:.6f} to {D_new:.6f}, LP optimum t = {t:.6f}')


if __name__ == '__main__':
    main()
