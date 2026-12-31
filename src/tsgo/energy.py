"""
The energy of a configuration X of p points for a radius D, which measures how much the constraints are violated:

    E(X, D) = sum over pairs i < j of max(0, 2D - ||c_i - c_j||)^2 + sum over i of max(0, D - s_i)^2,

where s_i is the signed distance from c_i to the boundary of the container. E is 0 exactly when X is feasible for D.
"""

from typing import NamedTuple

import numpy as np

from tsgo.boundary import signed_distance
from tsgo.container import Container
from tsgo.norms import Norm


class Energy(NamedTuple):
    total: float  # E(X, D)
    of_points: (
        np.ndarray
    )  # E_i, shape (p,): the overlaps of point i with all others, plus its boundary violation
    gradient: np.ndarray  # the derivative of E with respect to X, shape (p, 3)
    radius_derivative: float  # the derivative of E with respect to D


def energy(points: np.ndarray, radius: float, container: Container, norm: Norm) -> Energy:
    """
    E and its derivatives. A pair counts once in the total but in full for both of its points, so the E_i add up to
    more than E when balls overlap.

    :param points: The configuration X, shape (p, 3).
    :param radius: The radius D.
    """
    p = len(points)
    offsets = points[:, None] - points[None]  # c_i - c_j
    # Few pairs overlap, so only those, each taken once, go any further.
    first, second = np.nonzero(np.triu(norm(offsets) < 2 * radius, k=1))
    near = offsets[first, second]
    overlaps = 2 * radius - norm(near)

    s, _, s_gradients = signed_distance(points, container, norm)
    crossings = np.maximum(0.0, radius - s)

    # Both points of every pair, to add up what each point gets.
    ends = np.concatenate([first, second])
    squares = overlaps**2
    total = squares.sum() + (crossings**2).sum()
    of_points = np.bincount(ends, np.concatenate([squares, squares]), p) + crossings**2
    # The derivative by the first point of every pair. The second gets the opposite.
    pulls = -2 * overlaps[:, None] * norm.gradient(near)
    coordinates = (3 * ends[:, None] + np.arange(3)).ravel()
    pulled = np.bincount(coordinates, np.concatenate([pulls, -pulls]).ravel(), 3 * p).reshape(p, 3)
    gradient = pulled - 2 * crossings[:, None] * s_gradients
    # A pair's overlap grows twice as fast as D, and its square twice as fast again.
    radius_derivative = 4 * overlaps.sum() + 2 * crossings.sum()

    return Energy(float(total), of_points, gradient, float(radius_derivative))


def vacancy_energy(
    sites: np.ndarray,
    points: np.ndarray,
    radius: float,
    container: Container,
    norm: Norm,
) -> np.ndarray:
    """
    V(v) for every site v: the energy that a ball of the given radius would have there, against all points of the
    configuration and the boundary.

    :param sites: The sites, shape (n, 3).
    :return: The energies, shape (n,).
    """
    overlaps = np.maximum(0.0, 2 * radius - norm(sites[:, None] - points[None]))
    s, _, _ = signed_distance(sites, container, norm)
    return (overlaps**2).sum(axis=1) + np.maximum(0.0, radius - s) ** 2


def largest_radius(points: np.ndarray, container: Container, norm: Norm) -> float:
    """
    D(X), the largest radius that the configuration supports: half the smallest distance between two points, or the
    smallest signed distance to the boundary, whichever is less. It is negative when a point is outside.
    """
    first, second = np.triu_indices(len(points), k=1)
    between = norm(points[first] - points[second]).min(initial=np.inf) / 2
    s, _, _ = signed_distance(points, container, norm)
    return float(min(between, s.min()))
