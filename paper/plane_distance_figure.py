"""
Draw the distance from a point to a plane, |h| / ||N||_*, for the l-infinity norm. The plane is seen from the side.

(a) One step of length 1 in the best direction lowers the height by the dual norm of N.
(b) The whole height h has to go, which takes a distance of |h| / ||N||_*.

    python paper/plane_distance_figure.py --out paper/figures/plane_distance.pdf
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

N, V, C = np.array([1.0, 2.0]), np.array([0.9, -0.45]), np.array([0.4, 2.8])
X = np.array([-2.6, 3.75])  # how far the plane and the lines of equal height are drawn


def level(height: float, x):
    """Where the line of points at this height is, at x."""
    return V[1] + (height - N[0] * (np.asarray(x) - V[0])) / N[1]


def ball(ax, radius: float, **style):
    ax.add_patch(Rectangle(C - radius, 2 * radius, 2 * radius, **style))


def arrow(ax, start, end, color, style='-|>', width=1.6):
    props = {'arrowstyle': style, 'color': color, 'lw': width, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 11}  # fmt: skip
    ax.annotate('', end, start, arrowprops=props, zorder=6)


def dot(ax, point, color, label, offset):
    ax.plot(*point, 'o', ms=4.5, color=color, mec='white', mew=0.6, zorder=8)
    ax.annotate(label, point, xytext=offset, textcoords='offset points', fontsize=TEXT + 1, zorder=9)  # fmt: skip


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    h = N @ (C - V)
    u = np.sign(N)  # the touching point of the l-infinity ball
    dual = N @ u
    distance = h / dual
    foot = C - distance * u  # y_F
    assert np.isclose(N @ (foot - V), 0) and np.isclose(abs(C - foot).max(), distance)
    assert np.isclose(N @ (C - u - V), h - dual)

    fig, axes = plt.subplots(1, 2, figsize=(6.244, 2.95))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.005, wspace=0.02)
    for ax in axes:
        ax.fill_between(X, level(0, X), -3, color='#ececf1', lw=0, zorder=0)
        ax.plot(X, level(0, X), color=INK, lw=1.6, zorder=4)
        ax.plot(X, level(h, X), ':', color=INK, lw=0.9, zorder=3)
        ax.text(X[1] + 0.1, level(0, X[1]), 'height $0$', va='center')
        ax.text(X[1] + 0.1, level(h, X[1]), 'height $h$', va='center')
        arrow(ax, V, V + 0.42 * N, INK)
        ax.annotate('$N$', V + 0.42 * N, xytext=(4, -5), textcoords='offset points', fontsize=TEXT + 1)  # fmt: skip
        dot(ax, V, INK, '$v$', (-3, -11))
        dot(ax, C, INK, '$c_i$', (2, -12))
        ax.set(xlim=(-2.65, 5.1), ylim=(-2.0, 4.95), aspect='equal')
        ax.axis('off')
    a, b = axes

    # Heights are measured along N, on the right of the ball.
    base = np.array([2.1, level(0, 2.1)])
    top = base + h / (N @ N) * N
    assert np.isclose(N @ (top - V), h)

    ball(a, 1, fc=LIGHT, ec=BALL, lw=1.2, alpha=0.55, zorder=2)
    a.plot(X, level(h - dual, X), ':', color=ACCENT, lw=1.2, zorder=3)
    a.text(X[1] + 0.1, level(h - dual, X[1]), r'$h - \Vert N\Vert_*$', va='center', color=ACCENT)
    arrow(a, C, C - u, BALL)
    arrow(a, C, C + u, BALL, width=0.9)
    a.annotate('$-u^*$', C - u, xytext=(-17, -13), textcoords='offset points', fontsize=TEXT + 1, color=BALL)  # fmt: skip
    a.annotate('$u^*$', C + u, xytext=(3, 1), textcoords='offset points', fontsize=TEXT + 1, color=BALL)  # fmt: skip
    arrow(a, top, top - dual / (N @ N) * N, ACCENT, style='<|-|>', width=1.3)
    a.annotate(r'$\Vert N\Vert_*$', top - dual / (N @ N) * N / 2, xytext=(5, -5), textcoords='offset points', fontsize=TEXT + 1, color=ACCENT)  # fmt: skip
    a.set_title('(a) one step of length 1', fontsize=TITLE, pad=3)

    ball(b, distance, fc=LIGHT, ec=BALL, lw=1.2, alpha=0.55, zorder=2)
    ball(b, 1, fc='none', ec=BALL, lw=0.8, ls='--', zorder=3)
    arrow(b, C, foot, BALL)
    b.annotate('$d(c_i, y_F)$', foot, xytext=(19, 10), textcoords='offset points', fontsize=TEXT + 1, color=BALL, va='center', zorder=9)  # fmt: skip
    b.text(-2.35, -1.1, r'$d(c_i, y_F) = \dfrac{|h|}{\Vert N\Vert_*}$', fontsize=TEXT + 2, va='center')  # fmt: skip
    dot(b, foot, BALL, '$y_F$', (-9, -12))
    arrow(b, top, base, ACCENT, style='<|-|>', width=1.3)
    b.annotate('$|h|$', (top + base) / 2, xytext=(5, -5), textcoords='offset points', fontsize=TEXT + 1, color=ACCENT)  # fmt: skip
    b.set_title('(b) all the way to the plane', fontsize=TITLE, pad=3)
    fig.savefig(out, dpi=230)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/plane_distance.pdf')
    main(parser.parse_args().out)
