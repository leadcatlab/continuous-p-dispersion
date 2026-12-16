"""
Draw how Face.contains tests a point: drop one coordinate of the face and the point, then test the 2D point in the 2D
polygon. The dropped coordinate, the layers and the answers all come from tsgo.container.

    python paper/face_projection_figure.py --out paper/figures/face_projection.pdf
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from layered_polygon_figure import (
    ENTER,
    INK,
    LEAVE,
    LIGHT,
    TEXT,
    TITLE,
    crossings,
    draw_edges,
    search,
)
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from tsgo.container import Face

# The rings without their third coordinate. The hole runs opposite to the outer ring.
OUTER = [(0, 1.6), (1.2, 0), (6.6, 0.4), (7.4, 2.6), (6.2, 4.8), (4.0, 3.0), (1.6, 4.8)]
HOLE = [(3.1, 0.9), (3.4, 2.2), (5.0, 2.3), (5.2, 1.0)]
POINTS = {'q_1': (2.1, 1.75), 'q_2': (4.4, 1.75)}
FLOOR = -3.4  # the height at which the projected face is drawn


def lift(x: float, y: float) -> tuple[float, float, float]:
    """The point of the face's plane above (x, y)."""
    return x, y, 0.3 * x + 0.38 * y


def view(points) -> np.ndarray:
    """Where 3D points land on the page, seen from the front and above."""
    azimuth, elevation = np.radians([-66, 27])
    toward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])  # fmt: skip
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    return np.asarray(points, dtype=float) @ np.array([right, np.cross(toward, right)]).T


def patch(rings, **style):
    corners, codes = [], []
    for ring in rings:
        corners += [*ring, ring[0]]
        codes += [Path.MOVETO, *[Path.LINETO] * (len(ring) - 1), Path.CLOSEPOLY]
    return PathPatch(Path(corners, codes), **style)


def arrow(ax, start, end, width=1.4):
    props = {'arrowstyle': '-|>', 'color': INK, 'lw': width, 'shrinkA': 0, 'shrinkB': 0}
    ax.annotate('', view(end), view(start), arrowprops=props, zorder=8)


def label(ax, text, at, offset):
    ax.annotate(text, at, xytext=offset, textcoords='offset points', fontsize=TEXT + 1, ha='center', va='center', zorder=10)  # fmt: skip


def dot(ax, at, inside):
    ax.plot(*at, 'o', ms=5, mfc=LEAVE if inside else 'white', mec=INK, mew=1.1, zorder=9)


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    face = Face([lift(*v) for v in OUTER], [[lift(*v) for v in HOLE]])
    v1, v2, v3 = np.array(face.vertices[:3])
    normal = np.cross(v2 - v1, v3 - v1)
    face.normal = normal / np.linalg.norm(normal)
    assert not face._problems()
    i, j, layers = face._layers
    assert (i, j) == (0, 1)  # the third coordinate is dropped, because the normal is largest there
    inside = {name: face.contains(lift(*xy)) for name, xy in POINTS.items()}
    assert inside == {'q_1': True, 'q_2': False}

    fig = plt.figure(figsize=(6.244, 3.35))
    a = fig.add_axes([0.0, 0.0, 0.5, 0.93])
    b = fig.add_axes([0.53, 0.24, 0.46, 0.6])
    for ax, title in ((a, '(a) project the face and the points'), (b, '(b) test the 2D points')):
        ax.axis('off')
        ax.set_aspect('equal')
        fig.text(0.25 if ax is a else 0.76, 0.955, title, fontsize=TITLE, ha='center')

    # (a) the face, and below it the same face without its third coordinate
    rings = (face.vertices, *face.holes)
    floor = [[(x, y, FLOOR) for x, y, _ in ring] for ring in rings]
    a.add_patch(patch([view(r) for r in rings], fc=LEAVE, ec=LEAVE, alpha=0.38, lw=0, zorder=3))
    a.add_patch(patch([view(r) for r in rings], fc='none', ec=LEAVE, lw=1.5, zorder=4))
    a.add_patch(patch([view(r) for r in floor], fc=LIGHT, ec='none', alpha=0.35, zorder=1))
    a.add_patch(patch([view(r) for r in floor], fc='none', ec=INK, lw=1.2, zorder=2))
    for top, bottom in zip(face.vertices, floor[0], strict=True):
        a.plot(*view([top, bottom]).T, ':', color=INK, lw=0.5, zorder=1)
    for name, xy in POINTS.items():
        top, bottom = lift(*xy), (*xy, FLOOR)
        a.plot(*view([top, bottom]).T, ':', color=INK, lw=1.1, zorder=6)
        for point, text, offset in ((top, f'${name}$', (-9, 4)), (bottom, f"${name}'$", (-9, 1))):
            dot(a, view(point), inside[name])
            label(a, text, view(point), offset)
    label(a, '$F$', view(lift(6.1, 3.6)), (0, 0))
    label(a, "$F'$", view((6.1, 3.6, FLOOR)), (0, 0))
    foot = np.array(lift(5.9, 1.7))
    arrow(a, foot, foot + 1.5 * np.array(face.normal), width=1.6)
    label(a, '$N$', view(foot + 1.5 * np.array(face.normal)), (-9, 2))
    # The three coordinate directions.
    origin = np.array([-0.3, -1.6, FLOOR])
    for k, direction in enumerate(np.eye(3), start=1):
        arrow(a, origin, origin + 1.1 * direction, width=0.9)
        label(a, f'${k}$', view(origin + 1.1 * direction), [(6, -1), (4, 5), (0, 6)][k - 1])
    a.plot(*view(origin), alpha=0)  # arrows do not count when the limits are set
    a.autoscale_view()
    a.set_ylim(view(origin)[1] - 0.5, None)

    # (b) the 2D polygon, its edges colored by whether the line enters or leaves there
    flat = [[(v[i], v[j]) for v in ring] for ring in rings]
    b.add_patch(patch(flat, fc=LIGHT, ec='none', alpha=0.35, zorder=1))
    draw_edges(b, layers)
    height = POINTS['q_1'][1]
    b.plot([-0.4, 7.8], [height] * 2, ':', color=INK, lw=0.8, zorder=3)
    for name, xy in POINTS.items():
        assert xy[1] == height and search(layers, *xy)[1] == inside[name]
        dot(b, xy, inside[name])
        label(b, f"${name}'$", xy, (0, 9))
    for k, x in crossings(layers, height):
        b.plot(x, height, 'D', ms=4.5, color=ENTER if k % 2 else LEAVE, mec='white', mew=0.6, zorder=6)  # fmt: skip
    label(b, "$F'$", (6.0, 3.6), (0, 0))

    marks = [
        Line2D([], [], color=ENTER, lw=1.8, marker='D', ms=4.5, mec='white', label='line enters'),
        Line2D([], [], color=LEAVE, lw=1.8, marker='D', ms=4.5, mec='white', label='line leaves'),
        Line2D([], [], ls='', marker='o', ms=5, mfc=LEAVE, mec=INK, label='on the face'),
        Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=INK, label='not on the face'),
    ]
    fig.legend(handles=marks, loc='lower center', bbox_to_anchor=(0.76, 0.02), ncol=2, frameon=False, fontsize=TEXT)  # fmt: skip
    fig.savefig(out, dpi=230)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/face_projection.pdf')
    main(parser.parse_args().out)
