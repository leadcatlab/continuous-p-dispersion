"""
Draw what the linear programming polish does to a configuration that SUMT returns: the unit cube, p = 12 balls,
Euclidean norm.

(a) the configuration SUMT returns, with its contacts;
(b) the same configuration after the polish, with its contacts;
(c) the gap D* - D_k between each accepted LP step and the polished radius D*.

A contact is a pair with ||c_i - c_j|| - 2D <= TAU D, or a point with s_i(X) - D <= TAU D. Pair contacts are drawn
as segments between centers, and wall contacts as segments from the center to the wall.

Everything is computed: a feasible start from L-BFGS-B on E(., D), SUMT with the parameters of Table "Parameters of
SUMT", then the polish with the parameters in the text. The cube's signed distance is written out here, so the script
does not need the solver.

    python paper/lp_polish_result_figure.py --out paper/figures/lp_polish_result.pdf
"""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.optimize import linprog, minimize

LIGHT, BALL, ACCENT, INK = '#9bb7f5', '#4169e1', '#841ae8', '#222222'
TEXT, TITLE = 8, 9

P, SEED, TAU = 12, 0, 1e-6
HALF = 0.5  # the cube is [-0.5, 0.5]^3
ELEV, AZIM = np.radians(22), np.radians(-58)


def signed_distance(X: np.ndarray) -> np.ndarray:
    """s_i(X) for points inside the cube: the distance to the nearest face."""
    return np.min(HALF - np.abs(X), axis=1)


def pair_distances(X: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(len(X), 1)
    return np.linalg.norm(X[i] - X[j], axis=1)


def radius(X: np.ndarray) -> float:
    return float(min(pair_distances(X).min() / 2, signed_distance(X).min()))


def energy(X: np.ndarray, D: float) -> tuple[float, np.ndarray, float]:
    """E(X, D), its gradient in X, and its derivative in D."""
    i, j = np.triu_indices(len(X), 1)
    diff = X[i] - X[j]
    d = np.linalg.norm(diff, axis=1)
    v = np.maximum(0, 2 * D - d)
    grad = np.zeros_like(X)
    w = (-2 * v / d)[:, None] * diff
    np.add.at(grad, i, w)
    np.add.at(grad, j, -w)
    s = HALF - np.abs(X)
    k = np.argmin(s, axis=1)
    rows = np.arange(len(X))
    u = np.maximum(0, D - s[rows, k])
    grad[rows, k] += 2 * u * np.sign(X[rows, k])
    return float(np.sum(v**2) + np.sum(u**2)), grad, float(np.sum(4 * v) + np.sum(2 * u))


def sumt(X: np.ndarray, D: float, mu0=10.0, alpha=10.0, K=15, K_stop=3, eps=1e-8) -> np.ndarray:
    def phi(z, mu):
        E, g, gD = energy(z[:-1].reshape(P, 3), z[-1])
        return -(z[-1] ** 2) + mu * E, np.append(mu * g.ravel(), -2 * z[-1] + mu * gD)

    z, mu, same = np.append(X.ravel(), D), mu0, 0
    bounds = [(None, None)] * (3 * P) + [(0, None)]
    for _ in range(K):
        z_new = minimize(phi, z, args=(mu,), jac=True, method='L-BFGS-B', bounds=bounds).x
        same = same + 1 if np.max(np.abs(z_new - z)) <= eps else 0
        z, mu = z_new, alpha * mu
        if same == K_stop:
            break
    X = z[:-1].reshape(P, 3)
    assert energy(X, radius(X))[0] == 0
    return X


def polish(X: np.ndarray, delta0=1e-2, rtol=1e-13, max_steps=200) -> tuple[np.ndarray, list[float]]:
    """Sequential LP with a trust region; returns the configuration and the radius after each accepted step."""
    D = radius(X)
    delta, stall, history = delta0 * D, 0, [D]
    i, j = np.triu_indices(P, 1)
    for _ in range(max_steps):
        gamma = np.sqrt(3) * delta
        rows, rhs = [], []
        diff = X[i] - X[j]
        d = np.linalg.norm(diff, axis=1)
        for k in np.flatnonzero(d < 2 * D + 4 * gamma):  # pairs that could bind
            g = diff[k] / d[k]
            row = np.zeros(3 * P + 1)
            row[3 * i[k] : 3 * i[k] + 3], row[3 * j[k] : 3 * j[k] + 3], row[-1] = -g, g, 2
            rows.append(row)
            rhs.append(0.0)
        for a, k, sign in product(range(P), range(3), (1.0, -1.0)):  # faces that could bind
            if HALF - sign * X[a, k] < D + 2 * gamma:
                row = np.zeros(3 * P + 1)
                row[3 * a + k], row[-1] = sign, 1
                rows.append(row)
                rhs.append(HALF)
        cost = np.zeros(3 * P + 1)
        cost[-1] = -1
        bounds = [(x - delta, x + delta) for x in X.ravel()] + [(D, D + gamma)]
        res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method='highs')
        X_new = res.x[:-1].reshape(P, 3) if res.status == 0 else X
        if res.status == 0 and radius(X_new) > D * (1 + rtol):
            if res.x[-1] >= D + 0.99 * gamma:
                delta *= 2
            X, D, stall = X_new, radius(X_new), 0
            history.append(D)
        else:
            stall, delta = stall + 1, delta / 4
            if stall >= 3 or delta < 1e-14 * D:
                break
    return X, history


def contacts(X: np.ndarray, D: float) -> tuple[list[tuple[int, int]], list[tuple[int, int, float]]]:
    i, j = np.triu_indices(len(X), 1)
    near = pair_distances(X) - 2 * D <= TAU * D
    pairs = list(zip(i[near], j[near], strict=True))
    walls = [(a, k, sign) for a, k, sign in product(range(len(X)), range(3), (1.0, -1.0)) if HALF - sign * X[a, k] - D <= TAU * D]  # fmt: skip
    return pairs, walls


def rotation() -> np.ndarray:
    toward = np.array([np.cos(ELEV) * np.cos(AZIM), np.cos(ELEV) * np.sin(AZIM), np.sin(ELEV)])
    right = np.array([-np.sin(AZIM), np.cos(AZIM), 0.0])
    return np.array([right, np.cross(toward, right), toward])


def draw(ax, X: np.ndarray, D: float) -> tuple[int, int]:
    R = rotation()
    corners = np.array(list(product((-HALF, HALF), repeat=3)))
    edges = [
        (a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1
    ]
    for a, b in edges:
        axis = int(np.flatnonzero(corners[a] != corners[b])[0])
        back = all(
            R[2] @ (np.sign(corners[a][k]) * np.eye(3)[k]) < 0 for k in range(3) if k != axis
        )
        style = {'ls': (0, (3, 2)), 'lw': 0.6} if back else {'lw': 0.9}
        ax.plot(*(R[:2] @ corners[[a, b]].T), color=INK, zorder=1 if back else 100, **style)
    for c in X:
        ax.add_patch(Circle(R[:2] @ c, D, fc=LIGHT, ec='none', alpha=0.22, zorder=2))
    pairs, walls = contacts(X, D)
    for a, b in pairs:
        ax.plot(*(R[:2] @ X[[a, b]].T), color=ACCENT, lw=1.1, zorder=50, solid_capstyle='round')
    for a, k, sign in walls:
        foot = X[a].copy()
        foot[k] = sign * HALF
        ax.plot(*(R[:2] @ np.array([X[a], foot]).T), color=BALL, lw=0.9, zorder=49)
    for c in X:
        ax.plot(*(R[:2] @ c), 'o', color=INK, ms=2.2, zorder=60)
    ax.set_aspect('equal')
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-0.74, 0.76)
    ax.axis('off')
    return len(pairs), len(walls)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--out', default='paper/figures/lp_polish_result.pdf')
    out = Path(parser.parse_args().out)
    plt.rcParams.update(
        {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': TEXT, 'pdf.fonttype': 42}
    )

    rng = np.random.default_rng(SEED)
    D0 = (0.25 / (P * 4 / 3 * np.pi)) ** (1 / 3)  # 25% of the cube filled
    start = rng.uniform(-HALF, HALF, (P, 3))
    start = minimize(lambda x: energy(x.reshape(P, 3), D0)[0], start.ravel(), method='L-BFGS-B',
                     jac=lambda x: energy(x.reshape(P, 3), D0)[1].ravel()).x.reshape(P, 3)  # fmt: skip
    assert energy(start, D0)[0] < 1e-12
    unpolished = sumt(start, D0)
    polished, history = polish(unpolished)
    d_sumt, d_star = history[0], history[-1]

    fig_w, fig_h = 6.244, 4.1
    fig = plt.figure(figsize=(fig_w, fig_h))

    def axes_in(
        x0: float, y0: float, w: float, h: float
    ):  # position in inches from the bottom left
        return fig.add_axes((x0 / fig_w, y0 / fig_h, w / fig_w, h / fig_h))

    def label_in(x: float, y: float, text: str, size: float) -> None:
        fig.text(x / fig_w, y / fig_h, text, fontsize=size, ha='center')

    # Top row: the two configurations, side by side and centered.
    cube_w, cube_h, gap_w, row_y = 2.3, 2.0, 0.35, 1.75
    counts = []
    for k, (X, D, title) in enumerate(
        ((unpolished, d_sumt, '(a) after SUMT'), (polished, d_star, '(b) after the polish'))
    ):
        x0 = (fig_w - 2 * cube_w - gap_w) / 2 + k * (cube_w + gap_w)
        counts.append(draw(axes_in(x0, row_y, cube_w, cube_h), X, D))
        label_in(x0 + cube_w / 2, row_y + cube_h + 0.2, title, TITLE)
        label_in(x0 + cube_w / 2, row_y + cube_h + 0.03, f'$D = {D:.6f}$', TEXT)

    # Bottom row: the gap after each accepted step, across the full width so the steps separate.
    ax = axes_in(0.75, 0.42, fig_w - 0.95, 1.0)
    gap = d_star - np.array(history[:-1])
    steps = np.arange(len(gap))
    ax.semilogy(steps, gap, color=LIGHT, lw=0.8, zorder=1)
    ax.semilogy(steps, gap, ls='none', marker='o', ms=3.4, mfc=BALL, mec='white', mew=0.5, zorder=2)
    ax.set_xlim(-1.5, len(gap) + 0.5)
    ax.set_xlabel('accepted LP step $k$', fontsize=TEXT)
    ax.set_ylabel('$D^* - D_k$', fontsize=TEXT)
    ax.tick_params(labelsize=TEXT - 1)
    ax.grid(True, axis='y', which='major', color='#e3e3e3', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    label_in(fig_w / 2, 1.53, '(c) gap to the polished $D^*$ after each accepted step', TITLE)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f'wrote {out}: D from {d_sumt:.10f} to {d_star:.10f} in {len(history) - 1} accepted steps; '
          f'contacts (pairs, walls) {counts[0]} -> {counts[1]}')  # fmt: skip


if __name__ == '__main__':
    main()
