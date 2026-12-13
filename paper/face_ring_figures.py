"""
Draw how the order of a face's vertices sets its normal. The container is above the face in every panel.

turning_direction.pdf: one ring from two starting vertices. From (b), the first corner bends inward and N points out.
face_opening.pdf: a face with a hole, whose ring runs opposite to the outer ring.

    python paper/face_ring_figures.py --out-dir paper/figures
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as Outline

LIGHT, RING, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figures are drawn at the page's text width

L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
OUTER = [(0, 0), (5, 0), (5, 3), (0, 3)]
HOLE = [(1.7, 1), (1.7, 2), (3.3, 2), (3.3, 1)]


def flat(points) -> np.ndarray:
    """Where points of a horizontal plane land on the page, seen from the front and above."""
    x, y = np.asarray(points, dtype=float).T
    return np.stack([x + 0.45 * y, 0.6 * y], axis=-1)


def first_turn(ring) -> float:
    """The vertical part of (v2 - v1) x (v3 - v1). N points up, into the container, when it is positive."""
    (ax, ay), (bx, by), (cx, cy) = ring[:3]
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def arrow(ax, start, end, color, width=1.4, size=10, zorder=5):
    style = {'arrowstyle': '-|>', 'color': color, 'lw': width, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': size}  # fmt: skip
    ax.annotate('', end, start, arrowprops=style, zorder=zorder)


def draw_ring(ax, ring, color):
    """The edges of a ring, with an arrowhead in the middle of each to show its direction."""
    page = flat(ring)
    for a, b in zip(page, np.roll(page, -1, axis=0), strict=True):
        ax.plot(*np.array([a, b]).T, color=color, lw=1.3, solid_capstyle='round', zorder=4)
        middle, along = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
        arrow(ax, middle - 0.02 * along, middle + 0.1 * along, color, size=9)


def turning_direction(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.244, 1.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, wspace=0.04)
    panels = [
        (0, '(a) correct: turns the same way as the ring', [(-9, -10), (3, -10), (6, -2)]),
        (2, '(b) wrong: turns the other way', [(6, -2), (-12, -10), (5, 2)]),
    ]
    for ax, (start, title, offsets) in zip(axes, panels, strict=True):
        ring = L_SHAPE[start:] + L_SHAPE[:start]
        up = np.sign(first_turn(ring))
        assert up == (1 if start == 0 else -1)
        ax.add_patch(Polygon(flat(ring), fc=LIGHT, ec='none', alpha=0.4, zorder=1))
        ax.add_patch(Polygon(flat(ring[:3]), fc=ACCENT, ec=ACCENT, alpha=0.2, lw=0.8, ls='--', zorder=2))  # fmt: skip
        draw_ring(ax, ring, RING)
        for k, (point, offset) in enumerate(zip(flat(ring[:3]), offsets, strict=True), start=1):
            ax.plot(*point, 'o', ms=4.5, color=ACCENT, mec='white', mew=0.6, zorder=8)
            ax.annotate(f'$v_{k}$', point, xytext=offset, textcoords='offset points', fontsize=TEXT + 1)  # fmt: skip
        base = flat(ring[:1])[0]
        tip = base + np.array([0, 0.85 * up])
        arrow(ax, base, tip, INK, width=1.6, size=12, zorder=7)
        ax.annotate('$N$', tip, xytext=(5, -5 if up > 0 else 0), textcoords='offset points', fontsize=TEXT + 2)  # fmt: skip
        ax.set_title(title, fontsize=TITLE, pad=4)
        ax.set(xlim=(-0.6, 3.1), ylim=(-0.4, 1.4), aspect='equal')
        ax.axis('off')
    fig.savefig(out)


def face_opening(out: Path) -> None:
    assert first_turn(OUTER) > 0 > first_turn(HOLE)
    fig, ax = plt.subplots(figsize=(6.244, 1.75))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    corners, codes = [], []
    for ring in (OUTER, HOLE):
        corners += [*flat(ring), flat(ring)[0]]
        codes += [Outline.MOVETO, *[Outline.LINETO] * (len(ring) - 1), Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(corners, codes), fc=LIGHT, ec='none', alpha=0.4, zorder=1))
    draw_ring(ax, OUTER, RING)
    draw_ring(ax, HOLE, ACCENT)

    base = flat(OUTER[:1])[0]
    arrow(ax, base, base + np.array([0, 1.2]), RING, width=1.6, size=12, zorder=7)
    # The hole's arrow goes down through the hole. The part behind the face is dotted.
    base = flat([(2.5, 1.5)])[0]
    behind, front, tip = 0.6, 0.0, -0.45
    ax.plot(*base, 'o', ms=3, color=ACCENT, zorder=7)
    ax.plot([base[0]] * 2, [base[1], behind], color=ACCENT, lw=1.6, zorder=7)
    ax.plot([base[0]] * 2, [behind, front], color=ACCENT, lw=1.6, ls=(0, (1, 1.3)), zorder=3)
    arrow(ax, (base[0], front), (base[0], tip), ACCENT, width=1.6, size=12, zorder=7)

    ax.text(-0.1, 1.08, '$N$, into the container', color=RING, fontsize=TEXT, ha='right', va='center')  # fmt: skip
    ax.text(base[0] + 0.12, tip + 0.1, "right-hand rule on the hole's ring", color=ACCENT, fontsize=TEXT, va='center')  # fmt: skip
    ax.annotate('outer ring', flat([(5, 1)])[0], xytext=(10, 0), textcoords='offset points', color=RING, fontsize=TEXT, va='center')  # fmt: skip
    ax.annotate("hole's ring", flat([(3.3, 1.4)])[0], xytext=(6, 0), textcoords='offset points', color=ACCENT, fontsize=TEXT, va='center')  # fmt: skip
    ax.set(xlim=(-1.9, 7.2), ylim=(-0.55, 1.95), aspect='equal')
    ax.axis('off')
    fig.savefig(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out-dir', type=Path, default=Path('paper/figures'))
    folder = parser.parse_args().out_dir
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    turning_direction(folder / 'turning_direction.pdf')
    face_opening(folder / 'face_opening.pdf')
