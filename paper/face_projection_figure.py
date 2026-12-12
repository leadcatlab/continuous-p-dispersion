"""
Draw how Face.contains tests a footpoint: flatten the 3D face to 2D, then run the layered test on the 2D polygon.

The container is a made-up solid with a slanted roof, a notch, and a shaft through it. Its normals, the coordinate that is
dropped, the 2D polygon, its layers and the answers all come from tsgo.container, so the figure shows what the code does.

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
    column_shift,
    crossings,
    draw_edges,
    search,
)
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from tsgo.container import Container, Face

# The solid seen from above, counterclockwise, and the height of its roof.
OUTER = [(0, 1.6), (1.2, 0), (6.6, 0.4), (7.4, 2.6), (6.2, 4.8), (4.0, 3.0), (1.6, 4.8)]
HOLE = [(3.1, 0.9), (3.4, 2.2), (5.0, 2.3), (5.2, 1.0)]  # clockwise
SHADOW = -3.6  # where the flattened face is drawn, below the solid


def roof(x, y):
    return 2.3 + 0.3 * x + 0.38 * y


def solid() -> Container:
    def wall(p, q):  # counterclockwise seen from inside the solid
        return Face([(*q, 0.0), (*p, 0.0), (*p, roof(*p)), (*q, roof(*q))])

    # The roof is seen from below, so its rings run the other way. It must not start at the notch: the first three vertices
    # of a ring have to turn the same way as the whole ring.
    reversed_outer = OUTER[2::-1] + OUTER[:2:-1]
    top = Face(
        [(*p, roof(*p)) for p in reversed_outer], [[(*p, roof(*p)) for p in HOLE[::-1]]], 'roof'
    )
    bottom = Face([(*p, 0.0) for p in OUTER], [[(*p, 0.0) for p in HOLE]], 'floor')
    walls = [
        wall(p, q) for ring in (OUTER, HOLE) for p, q in zip(ring, ring[1:] + ring[:1], strict=True)
    ]
    return Container([top, bottom, *walls])


def camera(azimuth: float, elevation: float):
    a, e = np.radians([azimuth, elevation])
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    M = np.array([right, np.cross(toward, right)])
    return toward, lambda points: np.atleast_2d(np.asarray(points, dtype=float)) @ M.T


def patch(rings, **style):
    codes = [
        c for r in rings for c in [Path.MOVETO] + [Path.LINETO] * (len(r) - 1) + [Path.CLOSEPOLY]
    ]
    return PathPatch(Path(np.concatenate([np.vstack([r, r[:1]]) for r in rings]), codes), **style)


def dot(ax, p, filled, size=5):
    ax.plot(*p, 'o', ms=size, mfc=LEAVE if filled else 'white', mec=INK, mew=1.1, zorder=9)


def is_inside(container: Container, x: np.ndarray) -> bool:
    """Whether x is in the solid, by counting the faces straight below it."""
    down, hits = np.array([0, 0, -1.0]), 0
    for f in container.faces:
        n = np.array(f.normal)
        if abs(n @ down) > 1e-9:
            t = n @ (np.array(f.vertices[0]) - x) / (n @ down)
            hits += t > 0 and f.contains(x + t * down)
    return hits % 2 == 1


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    container = solid()
    face = container.faces[0]
    n = np.array(face.normal)
    i, j, layers = face._layers
    assert (i, j) == (0, 1)  # z is dropped, because the normal is largest there

    # Two points of the solid whose feet on the roof's plane land on the roof and in the shaft.
    feet = {'y_1': (2.1, 1.75), 'y_2': (4.4, 1.75)}
    feet = {name: np.array([*p, roof(*p)]) for name, p in feet.items()}
    points = {'x_1': feet['y_1'] + 2.2 * n, 'x_2': feet['y_2'] + 2.2 * n}
    on_face = {name: face.contains(p) for name, p in feet.items()}
    assert on_face == {'y_1': True, 'y_2': False}
    assert all(is_inside(container, x) for x in points.values())
    for f in container.faces:  # a small step along each normal must lead into the solid
        corner = np.mean(f.vertices[:3], axis=0)
        assert is_inside(
            container, 0.98 * corner + 0.02 * np.array(f.vertices[1]) + 0.01 * np.array(f.normal)
        )

    fig = plt.figure(figsize=(6.244, 4.75))
    a = fig.add_axes([0.0, 0.0, 0.5, 0.94])
    b = fig.add_axes([0.53, 0.555, 0.46, 0.385])
    c = fig.add_axes([0.53, 0.145, 0.46, 0.335])
    for ax in (a, b, c):
        ax.axis('off')

    # (a) the solid, its roof, and the roof with z dropped
    toward, view = camera(-66, 27)
    order = sorted(container.faces, key=lambda f: np.mean(f.vertices, axis=0) @ toward)
    for f in order:
        rings = [view(r) for r in (f.vertices, *f.holes)]
        near = np.array(f.normal) @ toward < 0
        if f is face:
            continue
        a.add_patch(
            patch(rings, fc=LIGHT, ec=LEAVE, lw=0.5, alpha=0.16 if near else 0.22, zorder=2)
        )
    roof_rings = [view(r) for r in (face.vertices, *face.holes)]
    a.add_patch(patch(roof_rings, fc=LEAVE, ec='none', alpha=0.38, zorder=3))
    a.add_patch(patch(roof_rings, fc='none', ec=LEAVE, lw=1.6, zorder=4))
    flat = [[(x, y, SHADOW) for x, y, _ in r] for r in (face.vertices, *face.holes)]
    a.add_patch(patch([view(r) for r in flat], fc=LIGHT, ec='none', alpha=0.35, zorder=1))
    a.add_patch(patch([view(r) for r in flat], fc='none', ec=INK, lw=1.4, zorder=2))
    for x, y, z in face.vertices:
        a.plot(*view([(x, y, z), (x, y, SHADOW)]).T, ':', color=INK, lw=0.5, zorder=1)
    for name, y in feet.items():
        x = points[name.replace('y', 'x')]
        a.plot(*view([x, y]).T, '-', color=INK, lw=1, zorder=7)
        a.plot(*view([y, [y[0], y[1], SHADOW]]).T, ':', color=INK, lw=1, zorder=6)
        a.plot(*view(x)[0], 'o', ms=4, color=INK, zorder=9)
        dot(a, view(y)[0], on_face[name])
        dot(a, view([y[0], y[1], SHADOW])[0], on_face[name])
        label = {
            'ha': 'left',
            'va': 'center',
            'textcoords': 'offset points',
            'fontsize': TEXT + 1,
            'zorder': 10,
        }
        a.annotate(f'${name.replace("y", "x")}$', view(x)[0], xytext=(5, -3), **label)
        a.annotate(f'${name}$', view(y)[0], xytext=(-13, 5), **label)
        a.annotate(f"$y_{name[-1]}'$", view([y[0], y[1], SHADOW])[0], xytext=(5, -5), **label)
    a.set_aspect('equal')
    fig.text(0.25, 0.957, '(a) drop one coordinate', fontsize=TITLE, ha='center')
    low = view(flat[0]).min(axis=0)
    a.text(view([(3.7, 0, SHADOW)])[0, 0], low[1] - 0.55, 'the face without $z$, in the $(x, y)$ plane', ha='center',
           fontsize=TEXT)  # fmt: skip
    a.autoscale_view()
    a.set_ylim(low[1] - 1.0, None)

    # (b) the 2D polygon
    flat_2d = [np.array([(v[i], v[j]) for v in r]) for r in (face.vertices, *face.holes)]
    b.add_patch(patch(flat_2d, fc=LIGHT, ec='none', alpha=0.35, zorder=1))
    draw_edges(b, layers)
    fig.text(0.76, 0.957, '(b) the 2D polygon', fontsize=TITLE, ha='center')
    b.set_aspect('equal')

    # (c) its layers
    shift = column_shift(layers)
    bottom, top = flat_2d[0][:, 1].min(), flat_2d[0][:, 1].max()
    pad = 0.04 * (top - bottom)
    count = len(layers)
    for k in range(0, count, 2):
        c.add_patch(
            Rectangle(
                (k + 0.04, bottom - pad),
                1.92,
                top - bottom + 2 * pad,
                fc='#eef1fa',
                ec='none',
                zorder=0,
            )
        )
    draw_edges(c, layers, shift)
    for k in range(count):
        c.annotate(f'layer {k + 1}', (k + 0.5, bottom - pad), xytext=(0, -10), textcoords='offset points', ha='center',
                   fontsize=TEXT, color=LEAVE if k % 2 else ENTER)  # fmt: skip
    c.set_xlim(0, count)
    c.set_title('(c) its layers', fontsize=TITLE)

    for name, p in feet.items():
        q = float(p[i]), float(p[j])
        _, found = search(layers, *q)
        assert found == on_face[name]
        dot(b, q, found)
        b.annotate(f"$y_{name[-1]}'$", q, xytext=(0, 5), textcoords='offset points', ha='center', fontsize=TEXT + 1,
                   zorder=10)  # fmt: skip
        for ax, left, right in (
            (b, flat_2d[0][:, 0].min() - 0.4, flat_2d[0][:, 0].max() + 0.4),
            (c, 0, count),
        ):
            ax.plot([left, right], [q[1]] * 2, ':', color=INK, lw=0.8, zorder=3)
        for k, x in crossings(layers, q[1]):
            style = {
                'ms': 4.5,
                'color': ENTER if k % 2 else LEAVE,
                'mec': 'white',
                'mew': 0.6,
                'zorder': 6,
            }
            b.plot(x, q[1], 'D', **style)
            c.plot(shift(k - 1, x), q[1], 'D', **style)

    marks = [
        Line2D([], [], color=ENTER, lw=1.8, marker='D', ms=4.5, mec='white', label='line enters'),
        Line2D([], [], color=LEAVE, lw=1.8, marker='D', ms=4.5, mec='white', label='line leaves'),
        Line2D([], [], ls='', marker='o', ms=5, mfc=LEAVE, mec=INK, label='on the face'),
        Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=INK, label='not on the face'),
    ]
    fig.legend(
        handles=marks,
        loc='lower center',
        bbox_to_anchor=(0.76, 0.0),
        ncol=2,
        frameon=False,
        fontsize=TEXT,
    )
    fig.savefig(out, dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/face_projection.pdf')
    main(parser.parse_args().out)
