"""
The Sequential Unconstrained Minimization Technique (SUMT), which moves the points and increases D together. It
minimizes Phi_mu(X, D) = -D^2 + mu E(X, D) for a growing penalty factor mu.
"""

import numpy as np
from scipy.optimize import minimize

from tsgo.container import Container
from tsgo.energy import energy, largest_radius
from tsgo.norms import Norm
from tsgo.tabu import EPSILON, local_solve

# E has kinks where a point is equally close to several faces, and optima often lie on them. A line search from there
# has to shrink its step a long way. With SciPy's 20 tries it can fail without moving, which looks like convergence.
# A solve also stops once a step lowers the value by a relative 1e-15 or less, a few times the rounding error.
LBFGSB_OPTIONS = {'ftol': 1e-15, 'gtol': 1e-10, 'maxls': 100}

FIRST_FACTOR = 10.0  # mu_0
GROWTH = 10.0  # alpha: mu grows by this factor after every iteration
ITERATIONS = 15  # K
UNCHANGED = 3  # K': stop after this many iterations in a row without change
LOWERING = 0.95  # the factor by which D is lowered when the result is infeasible
ATTEMPTS = 5  # how often D can be lowered
RESTART_FACTOR = FIRST_FACTOR * GROWTH**3  # the first mu after lowering D
RESTART_ITERATIONS = 5
MARGIN = 1e-9  # D is reported as D(X) (1 - MARGIN), to guard against rounding


def penalty(
    points: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
    factor: float = FIRST_FACTOR,
    iterations: int = ITERATIONS,
) -> tuple[np.ndarray, float]:
    """
    Minimize Phi_mu with L-BFGS-B over (X, D) with D >= 0, for mu = factor, factor * GROWTH, and so on, each time from
    the result before. It stops early when neither X nor D changes by more than EPSILON for UNCHANGED iterations in a
    row.

    :param points: The starting configuration, shape (p, 3). It is not changed.
    :param radius: The starting radius D.
    :return: The configuration and radius found.
    """
    p = len(points)

    def value_and_gradient(variables: np.ndarray) -> tuple[float, np.ndarray]:
        radius = variables[-1]
        result = energy(variables[:-1].reshape(p, 3), radius, container, norm)
        value = -(radius**2) + factor * result.total
        slope = -2 * radius + factor * result.radius_derivative
        return value, np.append(factor * result.gradient.ravel(), slope)

    variables = np.append(points.ravel(), radius)
    bounds = [(None, None)] * (3 * p) + [(0, None)]
    unchanged = 0
    for _ in range(iterations):
        found = minimize(
            value_and_gradient,
            variables,
            jac=True,
            method='L-BFGS-B',
            bounds=bounds,
            options=LBFGSB_OPTIONS,
        ).x
        unchanged = unchanged + 1 if np.abs(found - variables).max() <= EPSILON else 0
        variables = found
        factor *= GROWTH
        if unchanged == UNCHANGED:
            break
    return variables[:-1].reshape(p, 3), float(variables[-1])


def sumt(
    points: np.ndarray, radius: float, container: Container, norm: Norm
) -> tuple[np.ndarray, float]:
    """
    Increase D from a feasible configuration. While the result is infeasible, D is lowered and the penalty iterations
    are continued from a large mu.

    :param points: A feasible configuration for the radius, shape (p, 3). It is not changed.
    :param radius: The radius D.
    :return: A configuration and its radius D(X) (1 - MARGIN), at which it is feasible with no tolerance. If no
        attempt ends with all points inside and apart, D(X) <= 0, and the radius returned is the last one tried.
    """
    points, radius = penalty(points, radius, container, norm)
    attempts = 0
    while energy(points, radius, container, norm).total >= EPSILON and attempts < ATTEMPTS:
        supported = largest_radius(points, container, norm)
        radius *= LOWERING
        if supported > 0:
            radius = min(radius, supported * (1 - MARGIN))
        points, _ = local_solve(points, radius, container, norm)
        points, radius = penalty(
            points, radius, container, norm, RESTART_FACTOR, RESTART_ITERATIONS
        )
        attempts += 1

    supported = largest_radius(points, container, norm)
    if supported > 0:
        radius = supported * (1 - MARGIN)
    return points, radius
