"""
Draw what the dual norm measures, and how it gives the distance from a point to a face, for three norms in the plane.

(a) The line N.u = t is pushed along N until it last touches the unit ball. The value of t there is the dual norm of N.
(b) A ball around c grows until it touches the wall N.y = b. Its radius is then |N.c - b| divided by the dual norm.

    python paper/dual_norm_figure.py --out paper/figures/dual_norm.pdf
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

LIGHT, BALL, TOUCH, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

N = np.array([1.0, 2.0])
B = 3.0  # the wall is N.y = B, and c is the origin, so |N.c - B| = 3
NORMS = {1: r'$\ell_1$', 2: r'$\ell_2$', np.inf: r'$\ell_\infty$'}
DUAL = {1: np.inf, 2: 2, np.inf: 1}
DUAL_TEXT = {1: r'2', 2: r'\sqrt{5}', np.inf: r'3'}


def unit_ball(q) -> np.ndarray:
    """Points around the boundary of the unit ball, with the corners among them."""
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    u = np.column_stack([np.cos(angles), np.sin(angles)])
    return u / np.linalg.norm(u, ord=q, axis=1)[:, None]


def touching_point(q) -> np.ndarray:
    """The point u of the unit ball where N.u is largest. It is unique for this N."""
    return {1: np.array([0.0, 1.0]), 2: N / np.linalg.norm(N), np.inf: np.array([1.0, 1.0])}[q]


def level_line(t: float, x) -> np.ndarray:
    """The height of the line N.y = t at x."""
    return (t - N[0] * np.asarray(x)) / N[1]


def dot(ax, point, color, label, offset, **kwargs):
    ax.plot(*point, 'o', ms=4.5, color=color, mec='white', mew=0.6, zorder=8)
    ax.annotate(label, point, xytext=offset, textcoords='offset points', fontsize=TEXT + 1, zorder=9, **kwargs)  # fmt: skip


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    fig, axes = plt.subplots(2, 3, figsize=(6.244, 4.9), height_ratios=[2.95, 3.65])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.905, bottom=0.055, hspace=0.42, wspace=0.05)
    x = np.array([-1.75, 1.95])

    for (q, name), top, bottom in zip(NORMS.items(), *axes, strict=True):
        ball, u = unit_ball(q), touching_point(q)
        dual = np.linalg.norm(N, ord=DUAL[q])
        distance = B / dual
        assert np.isclose(N @ u, dual) and np.isclose((ball @ N).max(), dual, atol=1e-4)
        for ax, low in ((top, -1.1), (bottom, -1.6)):
            ax.set(xlim=x, ylim=(low, 2.05 if ax is bottom else 1.85), aspect='equal')
            ax.axis('off')

        # (a) push the line until it last touches the unit ball
        top.set_title(name, fontsize=TITLE + 1, pad=2)
        top.add_patch(Polygon(ball, fc=LIGHT, ec=BALL, lw=1.2, alpha=0.55, zorder=2))
        for t in np.linspace(0, dual, 4)[:-1]:
            top.plot(x, level_line(t, x), color=INK, lw=0.6, ls=':', zorder=3)
        top.plot(x, level_line(dual, x), color=TOUCH, lw=1.5, zorder=4)
        top.annotate('', 0.42 * N, (0, 0), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 1, 'shrinkA': 0, 'shrinkB': 0}, zorder=6)  # fmt: skip
        top.text(-0.02, 0.42, '$N$', fontsize=TEXT + 1, ha='center', va='center', zorder=9, bbox={'fc': '#c6d6fa', 'ec': 'none', 'pad': 0.6})  # fmt: skip
        dot(top, u, TOUCH, '$u^*$', (3, 5))
        top.text(0.5, -0.1, rf'$\Vert N\Vert_* = N^\top u^* = {DUAL_TEXT[q]}$', transform=top.transAxes, ha='center', va='baseline', fontsize=TEXT + 1)  # fmt: skip

        # (b) grow a ball around c until it touches the wall
        wall = level_line(B, x)
        bottom.fill_between(x, wall, 3, color='#ececf1', lw=0, zorder=0)
        bottom.plot(x, wall, color=INK, lw=1.5, zorder=4)
        for scale in (1 / 3, 2 / 3):
            bottom.add_patch(Polygon(scale * distance * ball, fc='none', ec=BALL, lw=0.7, ls='--', zorder=3))  # fmt: skip
        bottom.add_patch(Polygon(distance * ball, fc=LIGHT, ec=BALL, lw=1.2, alpha=0.55, zorder=2))
        foot = B * N / (N @ N)
        if q != 2:
            bottom.plot(*np.array([(0, 0), foot]).T, color=INK, lw=0.8, ls=':', zorder=5)
            bottom.plot(*foot, 'o', ms=4, mfc='white', mec=INK, mew=0.9, zorder=7)
        bottom.plot(*np.array([(0, 0), distance * u]).T, color=TOUCH, lw=1.5, zorder=6)
        dot(bottom, distance * u, TOUCH, '$y^*$', (3, 5))
        dot(bottom, (0, 0), INK, '$c$', (-3, -11))
        bottom.text(0.5, -0.08, rf'distance $= 3\,/\,{DUAL_TEXT[q]} {"=" if q != 2 else chr(92) + "approx"} {distance:.3g}$', transform=bottom.transAxes, ha='center', va='baseline', fontsize=TEXT + 1)  # fmt: skip

    fig.text(0.02, 0.975, r'(a) push the line $N^\top u = t$ until it last touches the unit ball', fontsize=TITLE, va='center')  # fmt: skip
    fig.text(0.02, 0.492, r'(b) grow a ball around $c$ until it touches the wall $N^\top y = b$, where $|N^\top c - b| = 3$', fontsize=TITLE, va='center')  # fmt: skip
    fig.savefig(out, dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/dual_norm.pdf')
    main(parser.parse_args().out)
