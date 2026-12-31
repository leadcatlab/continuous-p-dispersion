"""
The global optimization: one run of tabu search and SUMT from new random configurations, with a last LP polish.
"""

from collections.abc import Callable
from math import ceil, inf, log
from time import perf_counter
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

from tsgo.boundary import signed_distance
from tsgo.container import Container
from tsgo.energy import largest_radius
from tsgo.norms import Norm
from tsgo.polish import polish
from tsgo.sumt import sumt
from tsgo.tabu import EPSILON, tabu_search

DENSITY = 0.25  # rho, the packing density behind the first estimate of D
RUNGS = 5  # the rungs a_k = LADDER^(k/2 - 1), k = 0, ..., RUNGS - 1
LADDER = 1.7
INRADIUS_SAMPLES = 64
INRADIUS_ITERATIONS = 400
ESCAPE = 1.02  # the escape phase aims at this many times D*
IMPROVEMENT = 1e-8  # an improvement is D > D* (1 + IMPROVEMENT)
ITERATIONS = 41  # at most this many per run, the first one included
TIME_LIMIT = 30 * 60.0  # seconds; what is running may finish


class Result(NamedTuple):
    points: np.ndarray  # the polished configuration, shape (p, 3)
    radius: float  # its radius
    unpolished_radius: float  # D* before the polish
    iterations: int  # how many were run, the first one included


def inradius(container: Container, norm: Norm) -> float:
    """
    An estimate of r_in, the radius of the largest ball in the norm that fits in the container: the best of random
    points, improved by Nelder-Mead. The random points are the same in every run.
    """
    points = container.sample(INRADIUS_SAMPLES, np.random.default_rng(0))
    distances = signed_distance(points, container, norm)[0]

    def negative_distance(point: np.ndarray) -> float:
        return -float(signed_distance(point[None], container, norm)[0][0])

    result = minimize(
        negative_distance,
        points[distances.argmax()],
        method='Nelder-Mead',
        options={'maxiter': INRADIUS_ITERATIONS, 'xatol': 1e-10, 'fatol': 1e-14},
    )
    return max(float(distances.max()), -float(result.fun))


def first_radii(run: int) -> list[float]:
    """
    The factors a that run number `run` tries for its first radius, in order: its rung a_k with k = run mod RUNGS,
    then down the ladder in half steps to a_0.
    """
    rungs = [LADDER ** (k / 2 - 1) for k in range(run % RUNGS + 1)]
    factors = [rungs[-1]]
    for lower, upper in zip(rungs[-2::-1], rungs[::-1], strict=False):
        factors += [(lower + upper) / 2, lower]
    return factors


def global_search(
    container: Container,
    p: int,
    norm: Norm,
    run: int,
    time_limit: float = TIME_LIMIT,
    until_time_limit: bool = False,
    on_iteration: Callable[[np.ndarray, float], None] | None = None,
) -> Result | None:
    """
    One run of the algorithm.

    :param p: The number of points.
    :param run: The run index k'. It picks the rung of the first radius and seeds the random generator.
    :param time_limit: Seconds after which no new iteration or tabu step starts.
    :param until_time_limit: Only the time limit ends the run, not ITERATIONS or the patience. For comparisons with
        other solvers at equal time.
    :param on_iteration: Called with D* and its configuration, not yet polished, after every iteration.
    :return: The best configuration, polished, or None if no first radius gives a feasible configuration.
    """
    deadline = perf_counter() + time_limit
    r_in = inradius(container, norm)
    volume_radius = (DENSITY * container.volume / (p * norm.unit_ball_volume)) ** (1 / 3)
    estimate = min(volume_radius, r_in)

    def feasible_radius(points: np.ndarray, radius: float) -> float:
        # A failed SUMT returns a radius that its configuration does not support.
        return radius if largest_radius(points, container, norm) > 0 else -np.inf

    # The first iteration, from lower and lower radii until one works.
    for factor in first_radii(run):
        rng = np.random.default_rng(run)
        radius = min(factor * estimate, r_in)
        points = container.sample(p, rng)
        points, _ = tabu_search(points, radius, container, norm, rng, deadline=deadline)
        points, radius = sumt(points, radius, container, norm)
        best_radius = feasible_radius(points, radius)
        if best_radius > 0:
            break
    else:
        return None
    best_points = points
    if on_iteration:
        on_iteration(best_points, best_radius)

    patience = inf if until_time_limit else ceil(3 * log(p))  # K_s
    most = inf if until_time_limit else ITERATIONS
    iterations, idle = 1, 0
    while iterations < most and idle < patience and perf_counter() < deadline:
        iterations += 1
        target = best_radius  # D', the radius to beat
        points = container.sample(p, rng)
        points, value = tabu_search(points, target, container, norm, rng, deadline=deadline)
        if value < EPSILON:
            points, radius = sumt(points, target, container, norm)
            if feasible_radius(points, radius) > best_radius:
                best_points, best_radius = points, radius

            if best_radius <= target * (1 + IMPROVEMENT):  # escape
                higher = ESCAPE * best_radius
                points, _ = tabu_search(points, higher, container, norm, rng, deadline=deadline)
                points, radius = sumt(points, higher, container, norm)
                if feasible_radius(points, radius) > best_radius:
                    best_points, best_radius = points, radius
        idle = 0 if best_radius > target * (1 + IMPROVEMENT) else idle + 1
        if on_iteration:
            on_iteration(best_points, best_radius)

    points, radius = polish(best_points, container, norm)
    return Result(points, radius, best_radius, iterations)
