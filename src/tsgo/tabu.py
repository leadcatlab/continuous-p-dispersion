"""
Tabu search for a configuration without energy at a fixed radius D.
"""

from math import inf, log
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from tsgo.container import Container
from tsgo.energy import energy, vacancy_energy
from tsgo.norms import Norm

# ftol = 0 keeps L-BFGS-B from stopping because E changes little: near feasibility all of E is small.
LBFGSB_OPTIONS = {'maxiter': 100, 'ftol': 0.0, 'gtol': 1e-10}

EPSILON = 1e-8  # a configuration with less energy than this counts as feasible
PATIENCE = 10  # beta: stop after this many steps in a row without a new best energy
TENURE = 7  # T: the number of steps that a move stays on the tabu list
MAX_ENTRIES = 20  # L: the length of the tabu list
GRID = 20  # moves are recorded on a grid with spacing D / GRID
SITES_PER_POINT = 10  # 10 p random points are tried as vacancy sites
HOPS = 10  # hops of basin hopping in every step

Key = tuple[int, tuple[int, ...]]  # a point's number and the grid cell that it moves to


def local_solve(
    points: np.ndarray, radius: float, container: Container, norm: Norm
) -> tuple[np.ndarray, float]:
    """
    L-BFGS-B on E(., D), from the given configuration.

    :param points: The starting configuration, shape (p, 3). It is not changed.
    :return: The configuration found and its energy.
    """

    def value_and_gradient(flat: np.ndarray) -> tuple[float, np.ndarray]:
        result = energy(flat.reshape(-1, 3), radius, container, norm)
        return result.total, result.gradient.ravel()

    result = minimize(
        value_and_gradient,
        points.ravel(),
        jac=True,
        method='L-BFGS-B',
        options=LBFGSB_OPTIONS,
    )
    return result.x.reshape(-1, 3), float(result.fun)


def move(
    points: np.ndarray,
    index: int,
    site: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
) -> tuple[np.ndarray, float]:
    """
    One move of the tabu search: put point number `index` on the site, then solve from there.

    :param points: The configuration, shape (p, 3). It is not changed.
    :param site: The vacancy site, shape (3,).
    :return: The configuration after the solve and its energy.
    """
    moved = points.copy()
    moved[index] = site
    return local_solve(moved, radius, container, norm)


def default_q(p: int) -> int:
    """
    Q, the number of points and of vacancy sites that a step considers.
    """
    return max(3, round(log(p)))


class TabuList:
    """
    The moves that are forbidden. A move that is added at step n is forbidden in the next `tenure` steps, and the list
    keeps the `length` moves added last.
    """

    def __init__(self, tenure: int = TENURE, length: int = MAX_ENTRIES) -> None:
        self.tenure = tenure
        self.length = length
        self._added: dict[Key, int] = {}  # the step at which every move was added, oldest first

    def add(self, key: Key, step: int) -> None:
        self._added.pop(key, None)  # a move that is added again goes to the end of the list
        self._added[key] = step
        while len(self._added) > self.length:
            del self._added[next(iter(self._added))]

    def forbids(self, key: Key, step: int) -> bool:
        return key in self._added and step - self._added[key] <= self.tenure


def best_move(
    points: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
    movers: np.ndarray,
    sites: np.ndarray,
    tabu: TabuList,
    step: int,
    best_energy: float,
) -> tuple[np.ndarray, float, Key, Key] | None:
    """
    Try every move of a point in `movers` to a site in `sites`, and take the one with the lowest energy among those
    allowed. A move is allowed if neither it nor its reverse is forbidden, or if it beats the best energy so far.

    :return: The configuration after the move, its energy, and the keys of the move and of its reverse. None if no move
        is allowed.
    """
    spacing = radius / GRID

    def key(index: int, position: np.ndarray) -> Key:
        return index, tuple(int(cell) for cell in np.floor(position / spacing))

    best = None
    for index in map(int, movers):
        for site in sites:
            moved, value = move(points, index, site, radius, container, norm)
            forward, reverse = key(index, site), key(index, points[index])
            forbidden = tabu.forbids(forward, step) or tabu.forbids(reverse, step)
            if (not forbidden or value < best_energy) and (best is None or value < best[1]):
                best = moved, value, forward, reverse
    return best


def basin_hop(
    points: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
    rng: np.random.Generator,
    hops: int = HOPS,
) -> tuple[np.ndarray, float]:
    """
    Monotonic basin hopping: move every point by up to D in each coordinate, solve, and keep the result only if its
    energy is lower.

    :param points: A configuration that has been solved already, shape (p, 3).
    :return: The best configuration and its energy.
    """
    value = energy(points, radius, container, norm).total
    for _ in range(hops):
        trial = points + rng.uniform(-radius, radius, size=points.shape)
        trial, trial_value = local_solve(trial, radius, container, norm)
        if trial_value < value:
            points, value = trial, trial_value
    return points, value


def tabu_search(
    points: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
    rng: np.random.Generator,
    q: int | None = None,
    deadline: float = inf,
) -> tuple[np.ndarray, float]:
    """
    Search for a configuration with energy below EPSILON at the given radius. Every step makes the best allowed move of
    a point with high energy to a vacancy site, followed by basin hopping. The search stops at a feasible
    configuration, after PATIENCE steps without a new best energy, or when the time is up.

    :param points: The starting configuration, shape (p, 3).
    :param rng: The random generator, for the vacancy sites and basin hopping.
    :param q: The number of points and of sites per step. default_q(p) if not given.
    :param deadline: A time.perf_counter() value. No new step starts after it.
    :return: The configuration with the lowest energy found, and that energy.
    """
    p = len(points)
    q = default_q(p) if q is None else q
    tabu = TabuList()

    points, value = local_solve(points, radius, container, norm)
    best_points, best_energy = points, value
    step = idle = 0
    while best_energy >= EPSILON and idle < PATIENCE and perf_counter() < deadline:
        step += 1
        of_points = energy(points, radius, container, norm).of_points
        movers = np.argsort(-of_points, kind='stable')[:q]
        sites = container.sample(SITES_PER_POINT * p, rng)
        vacancies = vacancy_energy(sites, points, radius, container, norm)
        sites = sites[np.argsort(vacancies, kind='stable')[:q]]

        chosen = best_move(points, radius, container, norm, movers, sites, tabu, step, best_energy)
        if chosen is not None:
            points, _, forward, reverse = chosen
            tabu.add(forward, step)
            tabu.add(reverse, step)

        points, value = basin_hop(points, radius, container, norm, rng)
        if value < best_energy:
            best_points, best_energy, idle = points, value, 0
        else:
            idle += 1
    return best_points, best_energy
