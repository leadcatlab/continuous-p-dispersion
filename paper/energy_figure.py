"""
Draw the two parts of the energy, for balls of radius D = 1.

energy.pdf: two balls, with no energy when they are apart, then more as they overlap more.
boundary_energy.pdf: one ball and a wall, with more energy the further the ball sticks out of the container.

    python paper/energy_figure.py --out-dir paper/figures
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

D = 1.0
PANELS = {  # distance between the centers
    '(a) no overlap: feasible': 2.4,
    '(b) small overlap: low energy': 1.6,
    '(c) large overlap: high energy': 0.8,
}
WALL_PANELS = {  # distance from the center to the wall, negative outside the container
    '(a) clear of the wall: feasible': 1.4,
    '(b) ball crosses the wall': 0.6,
    '(c) center outside': -0.6,
}


def dimension(ax, start, end, y, text, color):
    """A double arrow from start to end at height y, with its label below."""
    style = {'arrowstyle': '<|-|>', 'color': color, 'lw': 1.1, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 7}  # fmt: skip
    ax.annotate('', (end, y), (start, y), arrowprops=style, zorder=6)
    ax.text((start + end) / 2, y - 0.12, text, color=color, ha='center', va='top')


def two_balls(out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.244, 2.05))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)
    for ax, (title, distance) in zip(axes, PANELS.items(), strict=True):
        left, right = -distance / 2, distance / 2
        overlap = max(0.0, 2 * D - distance)
        balls = [Circle((x, 0), D, fc=LIGHT, ec='none', alpha=0.5, zorder=1) for x in (left, right)]
        for ball in balls:
            ax.add_patch(ball)
        if overlap:
            # The part of the right ball that is also in the left one.
            shared = Circle((right, 0), D, fc=ACCENT, ec='none', alpha=0.4, zorder=2)
            ax.add_patch(shared)
            shared.set_clip_path(balls[0])
            ax.plot([right - D, left + D], [0, 0], color=ACCENT, lw=2.2, solid_capstyle='butt', zorder=4)  # fmt: skip
        for x, name in ((left, '$c_i$'), (right, '$c_j$')):
            ax.add_patch(Circle((x, 0), D, fc='none', ec=BALL, lw=1.3, zorder=3))
            ax.plot(x, 0, 'o', ms=4.5, color=INK, mec='white', mew=0.6, zorder=8)
            ax.annotate(name, (x, 0), xytext=(0, 9), textcoords='offset points', fontsize=TEXT + 1, ha='center', va='center', zorder=9)  # fmt: skip
        rim = np.array([left, 0]) + D * np.array([np.cos(3.75), np.sin(3.75)])
        ax.plot([left, rim[0]], [0, rim[1]], color=BALL, lw=0.9, zorder=3)
        ax.annotate('$D$', (np.array([left, 0]) + rim) / 2, xytext=(-4, 6), textcoords='offset points', color=BALL, ha='center', va='center')  # fmt: skip

        for x in (left, right):
            ax.plot([x, x], [0, -1.3], ':', color=INK, lw=0.6, zorder=3)
        dimension(ax, left, right, -1.22, r'$\Vert c_i - c_j\Vert$', INK)
        amount = rf'overlap ${overlap:.1f}$,  energy ${overlap**2:.2f}$' if overlap else 'overlap $0$,  energy $0$'  # fmt: skip
        ax.text(0, -1.95, amount, ha='center', va='center', color=ACCENT if overlap else INK)
        ax.set_title(title, fontsize=TITLE, pad=3)
        ax.set(xlim=(-2.35, 2.35), ylim=(-2.15, 1.1), aspect='equal')
        ax.axis('off')
    fig.savefig(out, dpi=230)


def ball_and_wall(out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.244, 2.2))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)
    for ax, (title, signed) in zip(axes, WALL_PANELS.items(), strict=True):
        # The wall is at x = 0, with the container on its left.
        center, distance = -signed, abs(signed)
        out_by = max(0.0, D - signed)
        ax.add_patch(Rectangle((0, -1.15), 2.2, 2.6, fc='#ececf1', ec='none', zorder=0))
        ax.plot([0, 0], [-1.15, 1.45], color=INK, lw=1.6, zorder=4)
        ax.text(-2.45, 1.25, '$C$', fontsize=TEXT + 1, ha='center', va='center')
        ax.text(0.1, 1.25, r'$\partial C$', fontsize=TEXT + 1, ha='left', va='center', zorder=9)

        ball = Circle((center, 0), D, fc=LIGHT, ec='none', alpha=0.5, zorder=1)
        ax.add_patch(ball)
        if out_by:
            outside = Rectangle((0, -D), 2 * D, 2 * D, fc=ACCENT, ec='none', alpha=0.4, zorder=2)
            ax.add_patch(outside)
            outside.set_clip_path(ball)
            ax.plot([0, center + D], [0, 0], color=ACCENT, lw=2.2, solid_capstyle='butt', zorder=5)
        ax.add_patch(Circle((center, 0), D, fc='none', ec=BALL, lw=1.3, zorder=3))
        ax.plot(center, 0, 'o', ms=4.5, color=INK, mec='white', mew=0.6, zorder=8)
        ax.annotate('$c_i$', (center, 0), xytext=(0, 9), textcoords='offset points', fontsize=TEXT + 1, ha='center', va='center', zorder=9)  # fmt: skip
        angle = 3.75 if signed > 0 else -0.61  # away from the wall
        shade = BALL if signed > 0 else INK  # blue is hard to see on purple
        rim = np.array([center, 0]) + D * np.array([np.cos(angle), np.sin(angle)])
        ax.plot([center, rim[0]], [0, rim[1]], color=shade, lw=0.9, zorder=3)
        ax.annotate('$D$', (np.array([center, 0]) + rim) / 2, xytext=(-4, 6 if signed > 0 else -6), textcoords='offset points', color=shade, ha='center', va='center')  # fmt: skip

        ax.plot([center] * 2, [0, -1.3], ':', color=INK, lw=0.6, zorder=3)
        ax.plot([0, 0], [-1.15, -1.3], ':', color=INK, lw=0.6, zorder=3)
        dimension(ax, min(center, 0), max(center, 0), -1.27, r'$d(c_i, \partial C)$', INK)
        amount = {
            0: '$O_i = 0$',
            1: rf'$O_i = (D - d)^2 = {out_by**2:.2f}$',
            2: rf'$O_i = (D + d)^2 = {out_by**2:.2f}$',
        }[0 if not out_by else 1 if signed > 0 else 2]
        assert np.isclose(out_by, 0 if signed >= D else D - distance if signed > 0 else D + distance)  # fmt: skip
        ax.text(-0.2, -1.98, amount, ha='center', va='center', color=ACCENT if out_by else INK)
        ax.set_title(title, fontsize=TITLE, pad=3)
        ax.set(xlim=(-2.65, 2.25), ylim=(-2.17, 1.47), aspect='equal')
        ax.axis('off')
    fig.savefig(out, dpi=230)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out-dir', type=Path, default=Path('paper/figures'))
    folder = parser.parse_args().out_dir
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    two_balls(folder / 'energy.pdf')
    ball_and_wall(folder / 'boundary_energy.pdf')
