"""
Draw the signed tetrahedra test of Feito and Torres (1997) with inward normals, as Container.contains uses it.

(a) The same idea in 2D: every edge and the point o span a triangle, +1 if the edge's normal points toward o, else -1.
(b) Adding the signs of the triangles that hold a point gives 1 inside the polygon and 0 outside.
(c) In 3D the edges become triangles and the triangles become tetrahedra.

The signs, the sums and the crossings are all computed here, and the sums are checked.

    python paper/signed_tetrahedra_figure.py --out paper/figures/signed_tetrahedra.pdf
"""

import argparse
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

LIGHT, PLUS, MINUS, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

# (a) and (b): a polygon listed counterclockwise, so that turning an edge to the left gives its inward normal.
SHAPE = np.array([(0, 0), (8, 0), (8, 6), (6, 6), (6, 2.4), (2, 2.4), (2, 6), (0, 6)], dtype=float)
APEX = np.array([-3.2, 3.0])
POINTS = {'c_1': (1, 3.5), 'c_2': (4, 4.8), 'c_3': (-1.6, 2.2)}

# (c): the unit cube, with the near face x = 0 and the far face x = 1 cut into triangles with inward normals.
APEX_3D = np.array([-1.5, 0.45, 0.35])
NEAR = [[(0, 0, 0), (0, 1, 0), (0, 1, 1)], [(0, 0, 0), (0, 1, 1), (0, 0, 1)]]
FAR = [[(1, 0, 0), (1, 1, 1), (1, 1, 0)], [(1, 0, 0), (1, 0, 1), (1, 1, 1)]]
TOWARD = np.array([1.0, 0.62, 0.6])  # where the ray from o leaves the cube


def color(sign: float) -> str:
    return PLUS if sign > 0 else MINUS


def inward(a, b) -> np.ndarray:
    """The inward unit normal of an edge of the polygon."""
    normal = np.array([a[1] - b[1], b[0] - a[0]])
    return normal / np.linalg.norm(normal)


def holds(corners, point) -> bool:
    """Whether a triangle in 2D or a tetrahedron in 3D holds a point."""
    corners = np.array(corners, dtype=float)
    weights = np.linalg.solve((corners[1:] - corners[0]).T, np.asarray(point) - corners[0])
    return bool(weights.min() > 0 and weights.sum() < 1)


def view(points) -> np.ndarray:
    """Where 3D points land on the page."""
    return np.asarray(points, dtype=float) @ np.array([[1.35, -0.12], [0.62, 0.36], [0.0, 1.0]])


def arrow(ax, start, end, shade, width=1.2, zorder=7):
    props = {'arrowstyle': '-|>', 'color': shade, 'lw': width, 'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 8}  # fmt: skip
    ax.annotate('', end, start, arrowprops=props, zorder=zorder)


def dot(ax, at, name, inside, offset):
    ax.plot(*at, 'o', ms=5, mfc=PLUS if inside else 'white', mec=INK, mew=1.1, zorder=9)
    label(ax, name, at, offset)


def label(ax, text, at, offset, **style):
    ax.annotate(text, at, xytext=offset, textcoords='offset points', fontsize=TEXT + 1, ha='center', va='center', zorder=10, **style)  # fmt: skip


def apex(ax, at):
    ax.plot(*at, 'o', ms=5, color=INK, zorder=9)
    label(ax, '$o$', at, (-8, 0))


def polygon_panels(a, b) -> None:
    edges = list(zip(SHAPE, np.roll(SHAPE, -1, axis=0), strict=True))
    signs = [np.sign(inward(p, q) @ (APEX - p)) for p, q in edges]

    for (p, q), sign in zip(edges, signs, strict=True):
        a.add_patch(Polygon([APEX, p, q], fc=color(sign), ec=color(sign), alpha=0.13, lw=0, zorder=1))  # fmt: skip
        for end in (p, q):
            a.plot(*np.array([APEX, end]).T, color=color(sign), lw=0.5, alpha=0.6, zorder=2)
        a.plot(*np.array([p, q]).T, color=color(sign), lw=2, solid_capstyle='round', zorder=5)
        middle = (p + q) / 2
        arrow(a, middle, middle + 0.95 * inward(p, q), color(sign))
    apex(a, APEX)
    label(a, '$N$', (8 - 0.95, 3), (-6, 0), color=PLUS)

    b.add_patch(Polygon(SHAPE, fc=LIGHT, ec=PLUS, alpha=0.5, lw=0, zorder=1))
    b.add_patch(Polygon(SHAPE, fc='none', ec=INK, lw=1, zorder=2))
    apex(b, APEX)
    for row, (name, point) in enumerate(POINTS.items()):
        point = np.array(point, dtype=float)
        crossings = []
        for (p, q), sign in zip(edges, signs, strict=True):
            # The ray is o + t (point - o), so it reaches the point at t = 1 and the edge at t.
            t, s = np.linalg.solve(np.array([point - APEX, p - q]).T, p - APEX)
            beyond = t > 1 and 0 < s < 1
            assert beyond == holds([APEX, p, q], point)
            if t > 0 and 0 < s < 1:
                crossings.append((t, sign, beyond))
        crossings.sort()
        total = sum(sign for _, sign, beyond in crossings if beyond)
        assert total == (name == 'c_1')
        b.plot(*np.array([APEX, APEX + (crossings[-1][0] + 0.15) * (point - APEX)]).T, ':', color=INK, lw=0.8, zorder=3)  # fmt: skip
        for t, sign, beyond in crossings:
            if beyond:
                b.plot(*(APEX + t * (point - APEX)), 'D', ms=5, color=color(sign), mec='white', mew=0.6, zorder=6)  # fmt: skip
        dot(b, point, f'${name}$', total == 1, (0, -9 if total else 9))
        terms = ''.join('+1' if sign > 0 else '-1' for _, sign, beyond in crossings if beyond)
        result = 'inside' if total == 1 else 'outside'
        b.text(-0.2, -1.15 - 0.95 * row, f'${name}$:  ${terms} = {total:.0f}$,  {result}', va='center')  # fmt: skip
    for ax in (a, b):
        ax.set(xlim=(-4.1, 9.2), ylim=(-3.5, 6.4))


def cube_panel(c) -> None:
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    for p, q in combinations(corners, 2):
        if np.abs(p - q).sum() == 1:
            c.plot(*view([p, q]).T, color=INK, lw=0.7, alpha=0.7, zorder=3)

    ray = TOWARD - APEX_3D
    points = {'c_1': APEX_3D + 0.8 * ray, 'c_2': APEX_3D + 0.33 * ray}
    totals = dict.fromkeys(points, 0)
    for triangle in NEAR + FAR:
        p, q, r = np.array(triangle, dtype=float)
        normal = np.cross(q - p, r - p)
        sign = np.sign(normal @ (APEX_3D - p))
        assert normal @ (0.5 - p) > 0  # into the cube
        assert sign == -np.sign(np.linalg.det([p - APEX_3D, q - APEX_3D, r - APEX_3D]))
        held = [name for name, x in points.items() if holds([APEX_3D, p, q, r], x)]
        for name in held:
            totals[name] += int(sign)
        if not held:
            continue
        for end in (p, q, r):
            c.plot(*view([APEX_3D, end]).T, color=color(sign), lw=0.8, zorder=4)
        for side in combinations((p, q, r), 2):
            c.add_patch(Polygon(view([APEX_3D, *side]), fc=color(sign), ec='none', alpha=0.1, zorder=2))  # fmt: skip
        c.add_patch(Polygon(view([p, q, r]), fc=color(sign), ec=color(sign), alpha=0.5, lw=1.2, zorder=5))  # fmt: skip
        middle = (p + q + r) / 3
        arrow(c, view(middle), view(middle + 0.3 * normal), color(sign), width=1.5, zorder=8)
        label(c, '$N$', view(middle + 0.3 * normal), (-8 * sign, 0), color=color(sign))
    assert totals == {'c_1': 1, 'c_2': 0}
    c.plot(*view([APEX_3D, APEX_3D + 1.12 * ray]).T, ':', color=INK, lw=0.9, zorder=6)
    apex(c, view(APEX_3D))
    dot(c, view(points['c_1']), '$c_1$', True, (-2, 9))
    dot(c, view(points['c_2']), '$c_2$', False, (0, 9))
    c.autoscale_view()


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    fig = plt.figure(figsize=(6.244, 4.3))
    a = fig.add_axes([0.0, 0.46, 0.49, 0.49])
    b = fig.add_axes([0.51, 0.46, 0.49, 0.49])
    c = fig.add_axes([0.03, 0.01, 0.55, 0.4])
    titles = ['(a) a signed triangle for every edge', '(b) adding the signs', '(c) in 3D, with signed tetrahedra']  # fmt: skip
    for ax, title, x, y in zip((a, b, c), titles, (0.25, 0.76, 0.25), (0.965, 0.965, 0.44), strict=True):  # fmt: skip
        ax.axis('off')
        ax.set_aspect('equal')
        fig.text(x, y, title, fontsize=TITLE, ha='center')
    polygon_panels(a, b)
    cube_panel(c)

    marks = [
        Patch(fc=PLUS, alpha=0.6, label='$+1$: $N$ points toward $o$'),
        Patch(fc=MINUS, alpha=0.6, label='$-1$: $N$ points away from $o$'),
        Line2D(
            [], [], ls='', marker='o', ms=5, mfc=PLUS, mec=INK, label='inside, the signs add to 1'
        ),
        Line2D(
            [], [], ls='', marker='o', ms=5, mfc='white', mec=INK, label='outside, they add to 0'
        ),
    ]
    fig.legend(handles=marks, loc='center left', bbox_to_anchor=(0.63, 0.21), frameon=False, fontsize=TEXT, labelspacing=0.9)  # fmt: skip
    fig.savefig(out, dpi=230)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/signed_tetrahedra.pdf')
    main(parser.parse_args().out)
