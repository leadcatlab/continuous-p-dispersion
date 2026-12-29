"""
Draw how the polish linearizes the constraints of the CpDP, for one point c_i of an L-shaped container in the plane,
with the other points held fixed, under (a) the Euclidean norm, (b) the l1 norm, and (c) the l-infinity norm.

The true region where c_i may go at radius t is bounded by the walls moved in by t, by the balls of radius 2t around
the other points c_1, c_2, c_3, and by the ball of radius t around the reflex corner v. Each distance ||x - c|| is
replaced by its linearization g . (x - c), where g is a subgradient of the norm at c_i - c (so ||g||_* = 1). The line
g . (x - c) = r touches the ball of radius r around c where the segment from c to c_i crosses the ball's boundary.
Under the Euclidean norm the line is the tangent there, at a right angle to the segment; under the l1 and l-infinity
norms it runs along the edge of the diamond or square that faces c_i. The lines cut out a polygon, which lies inside
the true region.

    python paper/lp_linearization_figure.py --out paper/figures/lp_linearization.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9

# The L-shaped container: the unit square without its upper-right quarter, as a counterclockwise ring.
RING = np.array([(0, 0), (1, 0), (1, 0.55), (0.55, 0.55), (0.55, 1), (0, 1)], dtype=float)
REFLEX = RING[3]
T = 0.09
CI = np.array([0.40, 0.355])
NEIGHBORS = np.array([(0.15, 0.52), (0.70, 0.18), (0.28, 0.12)])
LIMITS = (-0.13, 1.03)
ARROW = {
    'arrowstyle': '-|>',
    'color': INK,
    'lw': 0.6,
    'mutation_scale': 5,
    'shrinkA': 0,
    'shrinkB': 0,
}


def norm(Y: np.ndarray, metric: str) -> np.ndarray:
    if metric == 'euclidean':
        return np.linalg.norm(Y, axis=-1)
    return np.sum(np.abs(Y), axis=-1) if metric == 'l1' else np.max(np.abs(Y), axis=-1)


def subgradient(y: np.ndarray, metric: str) -> np.ndarray:
    """A g with g . y = ||y|| and dual norm 1."""
    if metric == 'euclidean':
        return y / np.linalg.norm(y)
    if metric == 'l1':
        return np.sign(y)
    k = int(np.argmax(np.abs(y)))  # l-infinity: only the largest component counts
    g = np.zeros_like(y)
    g[k] = np.sign(y[k])
    return g


def segment_distance(X: np.ndarray, a: np.ndarray, b: np.ndarray, metric: str) -> np.ndarray:
    if metric == 'euclidean':
        ab = b - a
        s = np.clip(((X - a) @ ab) / (ab @ ab), 0, 1)
        return np.linalg.norm(X - (a + s[..., None] * ab), axis=-1)
    # Every wall is axis-aligned, so the distance combines the offset across the wall and the overshoot along it:
    # their sum under l1 and their maximum under l-infinity.
    k = 0 if a[1] == b[1] else 1  # the coordinate that varies along the wall
    lo, hi = min(a[k], b[k]), max(a[k], b[k])
    along = np.maximum(0, np.maximum(lo - X[..., k], X[..., k] - hi))
    across = np.abs(X[..., 1 - k] - a[1 - k])
    return along + across if metric == 'l1' else np.maximum(along, across)


def inside(X: np.ndarray) -> np.ndarray:
    x, y = X[..., 0], X[..., 1]
    return (x > 0) & (x < 1) & (y > 0) & (y < 1) & ~((x > 0.55) & (y > 0.55))


def true_slack(X: np.ndarray, metric: str) -> np.ndarray:
    """min over all constraints of (distance - required distance); c_i may go where this is >= 0."""
    walls = np.min(
        [segment_distance(X, RING[k], RING[(k + 1) % 6], metric) for k in range(6)], axis=0
    )
    pairs = np.min([norm(X - c, metric) - 2 * T for c in NEIGHBORS], axis=0)
    return np.where(inside(X), np.minimum(walls - T, pairs), -1.0)


def linear_constraints(metric: str) -> list[tuple[np.ndarray, float, np.ndarray | None, float]]:
    """Rows (g, b, center, radius) meaning g . x >= b, each distance replaced by its linearization at c_i.

    center and radius give the ball the line touches; a wall's distance is already linear and has none.
    """
    rows = []
    for c in NEIGHBORS:  # ||x - c|| >= 2T  ->  g . (x - c) >= 2T
        g = subgradient(CI - c, metric)
        rows.append((g, g @ c + 2 * T, c, 2 * T))
    for k in range(6):
        a, b = RING[k], RING[(k + 1) % 6]
        ab = b - a
        s = ((CI - a) @ ab) / (ab @ ab)
        if 0 < s < 1:  # the foot is on the wall: the distance to an axis-aligned wall is linear
            n = np.array([-ab[1], ab[0]]) / np.linalg.norm(ab)  # inward normal
            rows.append((n, n @ a + T, None, 0.0))
    g = subgradient(CI - REFLEX, metric)  # the nearest point of both reflex walls is the corner
    rows.append((g, g @ REFLEX + T, REFLEX, T))
    return rows


def ball(center: np.ndarray, r: float, metric: str, **style):
    if metric == 'euclidean':
        return Circle(center, r, **style)
    if metric == 'l1':
        corners = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])
    else:
        corners = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)])
    return Polygon(center + r * corners, closed=True, **style)


def radius_label(ax, center: np.ndarray, r: float, text: str) -> np.ndarray:
    """A radius drawn along the axis direction that points most directly away from c_i."""
    away = center - CI
    k = int(np.argmax(np.abs(away)))
    e = np.zeros(2)
    e[k] = np.sign(away[k])
    ax.annotate('', center + r * e, center, arrowprops=ARROW, zorder=6)
    normal = np.array([-e[1], e[0]])
    ax.text(*(center + 0.5 * r * e + 0.035 * normal), text, fontsize=TEXT, ha='center', va='center', zorder=8)  # fmt: skip
    return normal  # the side the label is on


def name(ax, point: np.ndarray, text: str, toward: np.ndarray) -> None:
    ax.text(*(point + 0.045 * toward), text, fontsize=TEXT + 1, ha='center', va='center', zorder=8)


def draw(ax, metric: str) -> None:
    xs = np.linspace(*LIMITS, 1000)
    G = np.stack(np.meshgrid(xs, xs), axis=-1)
    ax.contourf(xs, xs, true_slack(G, metric), levels=[0, 10], colors=[LIGHT], alpha=0.9, zorder=1)
    rows = linear_constraints(metric)
    linear = np.min([G @ g - b for g, b, _, _ in rows], axis=0)
    ax.contourf(xs, xs, linear, levels=[0, 10], colors=[BALL], alpha=0.85, zorder=2)
    for center, r in [(c, 2 * T) for c in NEIGHBORS] + [(REFLEX, T)]:
        ax.add_patch(ball(center, r, metric, fc=ACCENT, ec='none', alpha=0.14, zorder=2))
        ax.add_patch(ball(center, r, metric, fc='none', ec=ACCENT, lw=0.7, zorder=4))
    allowed = linear >= 0
    for g, b, center, r in rows:
        if center is None or np.min(G[allowed] @ g - b) > 2e-3:
            continue  # draw only the lines that bound the polygon
        touch = center + r * (CI - center) / norm(
            CI - center, metric
        )  # the segment leaves the ball
        side = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        ax.plot(*np.array([center, CI]).T, color=ACCENT, lw=0.7, zorder=5)
        ax.plot(*np.array([touch - 0.3 * side, touch + 0.3 * side]).T, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=5)  # fmt: skip
        if metric == 'euclidean':  # a right-angle mark where the tangent meets the segment
            m, n = 0.018, g / np.linalg.norm(g)
            ax.plot(*np.array([touch - m * n, touch - m * n + m * side, touch + m * side]).T, color=INK, lw=0.5, zorder=5)  # fmt: skip
        ax.plot(*touch, 'o', ms=3, mfc='white', mec=ACCENT, mew=0.8, zorder=6)
    ax.add_patch(Polygon(RING, closed=True, fc='none', ec=INK, lw=1.0, zorder=6))
    for k, c in enumerate(NEIGHBORS):
        ax.plot(*c, 'o', color=INK, ms=2.6, zorder=7)
        side = radius_label(ax, c, 2 * T, '$2t$')
        name(ax, c, f'$c_{k + 1}$', -side)  # on the other side of the radius from its label
    ax.plot(*REFLEX, 'o', color=INK, ms=2.6, zorder=7)
    name(ax, REFLEX, '$v$', -radius_label(ax, REFLEX, T, '$t$'))
    y = 0.8  # the walls are moved in by t: mark it once, on the left wall
    ax.annotate('', (T, y), (0, y), arrowprops=ARROW, zorder=6)
    ax.text(T / 2, y + 0.03, '$t$', fontsize=TEXT, ha='center', va='bottom', zorder=8)
    ax.plot(*CI, 'o', color=INK, ms=3.2, zorder=7)
    ax.text(*(CI + np.array([0.035, -0.005])), '$c_i$', fontsize=TEXT + 1, ha='left', va='center', zorder=8)  # fmt: skip
    ax.set_xlim(*LIMITS)
    ax.set_ylim(*LIMITS)
    ax.set_aspect('equal')
    ax.axis('off')


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/lp_linearization.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    xs = np.linspace(0, 1, 600)
    G = np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)
    for metric in ('euclidean', 'l1', 'linf'):
        assert true_slack(CI[None], metric)[0] >= 0, 'c_i must be feasible'
        rows = linear_constraints(metric)
        allowed = np.min([G @ g - b for g, b, _, _ in rows], axis=0) >= 0
        assert np.all(true_slack(G[allowed], metric) >= -1e-12), 'the polygon must lie inside'

    fig = plt.figure(figsize=(6.244, 2.3))
    panels = (
        ('euclidean', '(a) Euclidean'),
        ('l1', r'(b) $\ell_1$'),
        ('linf', r'(c) $\ell_\infty$'),
    )
    for k, (metric, title) in enumerate(panels):
        draw(fig.add_axes((0.005 + k / 3, 0.0, 0.325, 0.88)), metric)
        fig.text((k + 0.5) / 3, 0.92, title, fontsize=TITLE, ha='center')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
