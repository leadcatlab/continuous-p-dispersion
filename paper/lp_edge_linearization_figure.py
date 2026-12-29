"""
Draw how the polish linearizes the distance from a point c_i to an edge e, in the plane, under (a) the Euclidean
norm, (b) the l1 norm, and (c) the l-infinity norm.

The edge e is a segment that is not parallel to either axis. The set of points within t of e is shaded: a stadium
under the Euclidean norm, and a hexagon (a diamond or a square swept along e) under the l1 and l-infinity norms.
q-hat is the point of e nearest to c_i^0, and h_ie satisfies

    ||h_ie||_* = 1,   h_ie . (c_i^0 - q-hat) = ||c_i^0 - q-hat||,   h_ie . (q - q-hat) <= 0 for every q on e,

so the linearized constraint d(c_i^0, e) + h_ie . (c_i - c_i^0) >= t says that c_i lies beyond the line
h_ie . (x - q-hat) = t, which touches the set where the segment from q-hat to c_i^0 leaves it. Under the Euclidean
norm h_ie points from q-hat to c_i^0. Under the l1 and l-infinity norms several h satisfy the first two conditions at
q-hat, and h_ie is the one perpendicular to e, so it does not point at c_i^0.

Everything is computed, and the script checks that the linearization lies below the true distance at random points.

    python paper/lp_edge_linearization_figure.py --out paper/figures/lp_edge_linearization.pdf
"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9

A, B = np.array([0.12, 0.18]), np.array([0.88, 0.52])  # the edge e
POINT = np.array([0.38, 0.84])  # c_i^0
T = 0.14
LINE_HALF = 0.42  # half the drawn length of the linearized constraint
LIMITS = ((-0.08, 1.08), (-0.04, 1.0))


def norm(z: np.ndarray, metric: str) -> float:
    z = np.asarray(z, dtype=float)
    if metric == 'euclidean':
        return float(np.linalg.norm(z))
    if metric == 'l1':
        return float(np.sum(np.abs(z)))
    return float(np.max(np.abs(z)))


def nearest_on_edge(c: np.ndarray, metric: str) -> np.ndarray:
    """The point of e nearest to c."""
    v = B - A
    if metric == 'euclidean':
        return A + np.clip((c - A) @ v / (v @ v), 0.0, 1.0) * v
    # The distance along e is convex and piecewise linear, so its minimum is at an endpoint or at a kink: where a
    # coordinate of c - q vanishes (l1) or two coordinates tie in absolute value (l-infinity).
    w = c - A
    cands = [0.0, 1.0] + [w[k] / v[k] for k in range(2) if v[k] != 0]
    for i, j in combinations(range(2), 2):
        for sign in (1.0, -1.0):
            if v[i] != sign * v[j]:
                cands.append((w[i] - sign * w[j]) / (v[i] - sign * v[j]))
    s = min(np.clip(cands, 0.0, 1.0), key=lambda s: norm(w - s * v, metric))
    return A + s * v


def edge_subgradient(c: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    """h with ||h||_* = 1, h . (c - q) = ||c - q|| and h . (B - A) = 0 (q is inside e here), from a small LP."""
    z = c - q
    if metric == 'euclidean':
        return z / np.linalg.norm(z)
    v = B - A
    if metric == 'l1':  # dual norm l-infinity: |h_k| <= 1
        A_ub, b_ub, bounds = None, None, [(-1, 1), (-1, 1)]
    else:  # dual norm l1: |h_1| + |h_2| <= 1
        A_ub = np.array([[s1, s2] for s1 in (-1, 1) for s2 in (-1, 1)], dtype=float)
        b_ub, bounds = np.ones(4), [(None, None), (None, None)]
    res = linprog(np.zeros(2), A_ub=A_ub, b_ub=b_ub, A_eq=np.array([z, v]), b_eq=[norm(z, metric), 0.0],
                  bounds=bounds, method='highs')  # fmt: skip
    assert res.status == 0, 'no h perpendicular to e satisfies the conditions'
    return res.x


def ball_ring(center: np.ndarray, metric: str) -> np.ndarray:
    """The boundary of the ball of radius T around center, as a closed ring."""
    if metric == 'euclidean':
        th = np.linspace(0, 2 * np.pi, 121)
        return center + T * np.column_stack([np.cos(th), np.sin(th)])
    corners = (
        [(1, 0), (0, 1), (-1, 0), (0, -1)]
        if metric == 'l1'
        else [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    )
    ring = T * np.array(corners + corners[:1], dtype=float)
    return center + ring


def neighborhood(metric: str) -> np.ndarray:
    """The boundary of {x : d(x, e) <= T}, as a closed ring."""
    if metric == 'euclidean':
        v = (B - A) / np.linalg.norm(B - A)
        n = np.array([-v[1], v[0]])
        th = np.linspace(-np.pi / 2, np.pi / 2, 60)
        cap_b = B + T * (np.cos(th)[:, None] * v + np.sin(th)[:, None] * n)
        cap_a = A + T * (-np.cos(th)[:, None] * v - np.sin(th)[:, None] * n)
        return np.vstack([cap_b, cap_a])
    corners = (
        [(1, 0), (0, 1), (-1, 0), (0, -1)]
        if metric == 'l1'
        else [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    )
    ball = T * np.array(corners, dtype=float)
    pts = np.vstack([A + ball, B + ball])
    return pts[ConvexHull(pts).vertices]


def draw(ax, metric: str) -> None:
    q = nearest_on_edge(POINT, metric)
    s = (q - A) @ (B - A) / ((B - A) @ (B - A))
    assert 0.0 < s < 1.0, 'q-hat should be inside e'
    d0 = norm(POINT - q, metric)
    assert d0 > T
    h = edge_subgradient(POINT, q, metric)
    dual = {'euclidean': np.linalg.norm(h), 'l1': np.max(np.abs(h)), 'linf': np.sum(np.abs(h))}[
        metric
    ]
    assert abs(dual - 1) < 1e-9 and abs(h @ (POINT - q) - d0) < 1e-9 and abs(h @ (B - A)) < 1e-9

    # The linearization lies below the true distance (checked at random points).
    X = np.random.default_rng(0).uniform(-1, 2, (20000, 2))
    true = np.array([norm(x - nearest_on_edge(x, metric), metric) for x in X])
    assert np.all(d0 + (X - POINT) @ h <= true + 1e-9)

    touch = q + T * (POINT - q) / d0  # where the segment from q-hat to c_i^0 leaves the set
    assert abs(h @ (touch - q) - T) < 1e-9

    ax.add_patch(
        Polygon(neighborhood(metric), closed=True, fc=LIGHT, ec=BALL, lw=0.8, alpha=0.55, zorder=1)
    )
    for end in (
        A,
        B,
    ):  # the balls of radius t around the ends of e; the set is one of them swept along e
        ax.plot(*ball_ring(end, metric).T, color=BALL, lw=0.7, ls=(0, (2.5, 1.8)), zorder=2)
    ax.plot(*np.array([A, B]).T, color=BALL, lw=1.8, solid_capstyle='round', zorder=3)

    along = np.array([-h[1], h[0]]) / np.linalg.norm(h)
    line = np.array([touch - LINE_HALF * along, touch + LINE_HALF * along])
    ax.plot(*line.T, color=ACCENT, lw=1.0, ls=(0, (4, 2.5)), zorder=4)

    ax.plot(*np.array([q, POINT]).T, color=INK, lw=0.7, ls=(0, (2, 1.6)), zorder=5)
    tip = touch + 0.13 * h / np.linalg.norm(h)
    ax.add_patch(FancyArrowPatch(touch, tip, arrowstyle='-|>', mutation_scale=7, color=ACCENT, lw=1.1,
                                 shrinkA=0, shrinkB=0, zorder=6))  # fmt: skip
    if metric == 'euclidean':  # right angle between the segment and the tangent line
        u, w = h / np.linalg.norm(h), along
        k = 0.03
        ax.plot(
            *np.array([touch + k * w, touch + k * w + k * u, touch + k * u]).T,
            color=INK,
            lw=0.5,
            zorder=5,
        )
    ax.plot(*q, 'o', ms=3.4, mfc=BALL, mec=INK, mew=0.6, zorder=7)
    ax.plot(*touch, 'o', ms=3.6, mfc='white', mec=INK, mew=0.7, zorder=7)
    ax.plot(*POINT, 'o', ms=3.6, mfc=INK, mec=INK, zorder=7)

    # Labels: e near its end, q-hat below it, c_i^0, h_ie at the arrow tip, and t halfway from q-hat to the dot.
    unit = (B - A) / np.linalg.norm(B - A)
    normal = np.array([-unit[1], unit[0]])
    ax.text(
        *(B + 0.05 * unit - 0.07 * normal),
        '$e$',
        color=BALL,
        fontsize=TEXT,
        ha='center',
        va='center',
    )
    ax.text(*(q - 0.06 * normal), r'$\hat q$', fontsize=TEXT, ha='center', va='center')
    ax.text(*(POINT + np.array([0.0, 0.055])), r'$c_i^0$', fontsize=TEXT, ha='center', va='center')
    away = -np.sign(along @ (POINT - touch)) or 1.0  # the side of the arrow away from c_i^0
    ax.text(*(tip - 0.02 * h / np.linalg.norm(h) + 0.065 * away * along), r'$h_{ie}$', color=ACCENT,
            fontsize=TEXT, ha='center', va='center')  # fmt: skip
    mid = (q + touch) / 2
    side = np.array([-(touch - q)[1], (touch - q)[0]]) / np.linalg.norm(touch - q)
    ax.text(*(mid - 0.04 * side), '$t$', fontsize=TEXT, ha='center', va='center')

    ax.set_xlim(*LIMITS[0])
    ax.set_ylim(*LIMITS[1])
    ax.set_aspect('equal')
    ax.axis('off')


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/lp_edge_linearization.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.244, 2.1))
    titles = ('(a) Euclidean', r'(b) $\ell_1$', r'(c) $\ell_\infty$')
    for ax, metric, title in zip(axes, ('euclidean', 'l1', 'linf'), titles, strict=True):
        draw(ax, metric)
        ax.set_title(title, fontsize=TITLE, pad=2)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
