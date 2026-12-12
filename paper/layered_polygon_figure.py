"""
Draw the layered point-in-polygon test of Wang, Li and Wu (2005), as simplified in Face.contains.

(a) A polygon with a hole, its edges colored by whether a line from the left enters or leaves there.
(b) The same edges sorted into layers and drawn side by side at their true heights.
(c) The binary search over the layers for each query point.

The layers and the answers come from the solver's own code, and the search steps are checked against those answers.

    python paper/layered_polygon_figure.py --out paper/figures/layered_polygon.pdf
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from tsgo.container import Face

LIGHT, LEAVE, ENTER, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9  # points at print size: the figure is drawn at the page's text width

OUTER = np.array(
    [
        [0, 2.4],
        [1.6, 0],
        [9, 0.3],
        [10, 3.2],
        [8.4, 6],
        [6.6, 3.9],
        [5, 5.6],
        [3.4, 3.3],
        [1.4, 5.6],
    ]
)
HOLE = np.array([[5.2, 1.0], [5.6, 2.6], [7.3, 2.9], [7.6, 1.3]])
QUERIES = {'x_1': (5.15, 4.5), 'x_2': (6.55, 4.5), 'x_3': (6.4, 1.9)}


def crossings(layers, y: float) -> list[tuple[int, float]]:
    """(layer number, x) for every layer the line at height y meets. Layers are numbered from 1 in the figures."""
    return [
        (k, x_low + slope * (y - y_low))
        for k, layer in enumerate(layers, start=1)
        for y_low, y_high, x_low, slope in layer
        if y_low <= y < y_high
    ]


def search(layers, x: float, y: float) -> tuple[list[str], bool]:
    """The steps Face.contains takes, in words. For these queries the middle layer always has an edge at height y."""
    hits = dict(crossings(layers, y))
    first, last, passed, steps = 1, len(layers), 0, []
    while first <= last:
        k = (first + last) // 2
        if x > hits[k]:
            steps.append(f'right of layer {k}')
            passed, first = k, k + 1
        else:
            steps.append(f'left of layer {k}')
            last = k - 1
    return steps, passed % 2 == 1


def ends(edge):
    """The x and y coordinates of the two ends of an edge."""
    y_low, y_high, x_low, slope = edge
    return np.array([x_low, x_low + slope * (y_high - y_low)]), [y_low, y_high]


def draw_edges(ax, layers, shift=None):
    for k, layer in enumerate(layers):
        color = LEAVE if k % 2 else ENTER
        for edge in layer:
            x, y = ends(edge)
            if shift:
                x = shift(k, x)
            ax.plot(x, y, color=color, lw=1.8, solid_capstyle='round', zorder=4)
            ax.plot(x, y, 'o', color=color, ms=2.6, zorder=5)


def column_shift(layers, width=0.62):
    """A function that squeezes layer k into its own column, from x = k to k + 1."""
    ranges = [np.ptp([ends(e)[0] for e in layer]) for layer in layers]
    lows = [min(ends(e)[0].min() for e in layer) for layer in layers]
    return lambda k, x: k + 0.5 + width * ((np.asarray(x) - lows[k]) / ranges[k] - 0.5)


def main(out: str) -> None:
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )
    # The polygon as a face in the plane z = 0.
    face = Face([(x, y, 0.0) for x, y in OUTER], [[(x, y, 0.0) for x, y in HOLE]])
    face.normal = np.array([0.0, 0.0, 1.0])
    i, j, layers = face._layers
    assert (i, j) == (0, 1)
    inside = {name: face.contains((*q, 0.0)) for name, q in QUERIES.items()}
    heights = sorted({y for _, y in QUERIES.values()}, reverse=True)

    fig = plt.figure(figsize=(6.244, 4.0))
    grid = fig.add_gridspec(2, 2, height_ratios=[3, 0.85], left=0.01, right=0.99, top=0.94, bottom=0.01, hspace=0.04,
                            wspace=0.06)  # fmt: skip
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    for ax in (a, b, c):
        ax.axis('off')
    for ax in (a, b):
        ax.set_ylim(-0.95, 6.5)

    # (a) the polygon
    rings = [OUTER, HOLE]
    codes = [
        code
        for r in rings
        for code in [Path.MOVETO] + [Path.LINETO] * (len(r) - 1) + [Path.CLOSEPOLY]
    ]
    path = Path(np.concatenate([np.vstack([r, r[:1]]) for r in rings]), codes)
    a.add_patch(PathPatch(path, fc=LIGHT, ec='none', alpha=0.35, zorder=1))
    draw_edges(a, layers)
    a.set_xlim(-1.1, 11)
    a.set_title('(a) where a line enters and leaves', fontsize=TITLE)
    for y in heights:
        a.plot([-0.9, 10.7], [y, y], ':', color=INK, lw=0.8, zorder=3)
    for name, (x, y) in QUERIES.items():
        a.plot(x, y, 'o', ms=5, mfc=LEAVE if inside[name] else 'white', mec=INK, mew=1.1, zorder=7)
        a.annotate(
            f'${name}$',
            (x, y),
            xytext=(0, 5),
            textcoords='offset points',
            ha='center',
            fontsize=TEXT + 1,
        )

    # (b) the layers, each squeezed into its own column
    shift = column_shift(layers)
    n = len(layers)
    for i in range(0, n, 2):
        b.add_patch(Rectangle((i + 0.04, -0.12), 1.92, 6.24, fc='#eef1fa', ec='none', zorder=0))
    draw_edges(b, layers, shift)
    for k in range(n):
        b.text(
            k + 0.5, -0.36, str(k + 1), ha='center', fontsize=TEXT, color=LEAVE if k % 2 else ENTER
        )
    for y in heights:
        b.plot([0, n], [y, y], ':', color=INK, lw=0.8, zorder=3)
        for k, x in crossings(layers, y):
            color = ENTER if k % 2 else LEAVE
            b.plot(shift(k - 1, x), y, 'D', ms=4.5, color=color, mec='white', mew=0.6, zorder=6)
            a.plot(x, y, 'D', ms=4.5, color=color, mec='white', mew=0.6, zorder=6)
    b.set_xlim(-0.55, n)
    b.text(-0.08, -0.36, 'layer', ha='right', fontsize=TEXT)
    b.set_title('(b) the edges sorted into layers', fontsize=TITLE)

    # (c) the search
    c.set_xlim(0, 1)
    c.set_ylim(0, 1)
    c.text(0.02, 0.93, '(c) binary search over the layers', fontsize=TITLE, va='center')
    row = 0.68
    for name, q in QUERIES.items():
        steps, found = search(layers, *q)
        assert found == inside[name]
        c.text(
            0.02,
            row,
            f'${name}$: ' + ('inside' if found else 'outside'),
            fontsize=TEXT,
            va='center',
        )
        c.text(0.15, row, ', then '.join(steps), fontsize=TEXT, va='center')
        row -= 0.24
    marks = [
        Line2D(
            [],
            [],
            color=ENTER,
            lw=1.8,
            marker='D',
            ms=4.5,
            mec='white',
            label='enters (odd layers)',
        ),
        Line2D(
            [],
            [],
            color=LEAVE,
            lw=1.8,
            marker='D',
            ms=4.5,
            mec='white',
            label='leaves (even layers)',
        ),
        Line2D([], [], ls='', marker='o', ms=5, mfc=LEAVE, mec=INK, label='inside'),
        Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=INK, label='outside'),
    ]
    c.legend(handles=marks, loc='upper right', frameon=False, fontsize=TEXT, bbox_to_anchor=(1, 1))
    fig.savefig(out, dpi=200)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/layered_polygon.pdf')
    main(parser.parse_args().out)
