"""
The linear programming polish: sequential linear programming from a feasible configuration, to increase D a bit more.
The constraints are linearized at the current configuration X0, and each linear program may move every coordinate by at
most delta.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array

from tsgo.container import Container
from tsgo.energy import largest_radius
from tsgo.norms import Norm
from tsgo.sumt import MARGIN

FIRST_REGION = 0.01  # the first delta, as a share of D
ACCEPT = 1e-13  # a step is accepted if D grows by more than this, relative to D
BOX_LIMITED = 0.99  # delta is doubled if t grew by at least this share of gamma
SMALLEST_REGION = 1e-13  # stop when delta is below this share of D
REJECTIONS = 3  # stop after this many rejected steps in a row
STEPS = 200
LP_OPTIONS = {'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10}


def linear_program(
    points: np.ndarray,
    radius: float,
    region: float,
    container: Container,
    norm: Norm,
) -> tuple[np.ndarray, float] | None:
    """
    The linear program at X0: maximize t over the points and t, subject to the linearized constraints, the trust region
    |(c_i - c0_i)_k| <= delta and D0 <= t <= D0 + gamma.

    The solver is given the steps (c_i - c0_i) / delta and (t - D0) / delta, so that all numbers stay of order one
    however small delta becomes.

    :param points: X0, shape (p, 3), with D(X0) > 0.
    :param radius: D0 = D(X0).
    :param region: delta.
    :return: The new configuration and t, or None if the solver fails.
    """
    p = len(points)
    reach = region * float(norm(np.ones(3)))  # gamma, the most a point can move in the norm

    # Pairs that could get closer than 2t: g . (c_i - c_j) >= 2t.
    first, second = np.triu_indices(p, k=1)
    offsets = points[first] - points[second]
    lengths = norm(offsets)
    near = lengths < 2 * radius + 4 * reach
    first, second = first[near], second[near]
    pair_normals = norm.gradient(offsets[near])
    pair_slacks = lengths[near] - 2 * radius

    # Edges that could get closer than t: d(c0_i, e) + h . (c_i - c0_i) >= t.
    starts = np.concatenate([face.edges[0] for face in container.faces])
    ends = np.concatenate([face.edges[1] for face in container.faces])
    along, to_edge = norm.edge_distance(points, starts, ends)
    at_edge, edge = np.nonzero(to_edge < radius + 2 * reach)
    edges = ends[edge] - starts[edge]
    nearest = starts[edge] + along[at_edge, edge][:, None] * edges
    edge_normals = norm.edge_gradient(points[at_edge] - nearest, edges, along[at_edge, edge])
    edge_slacks = to_edge[at_edge, edge] - radius

    # Faces that could get closer than t: sigma (N . c_i - b) / ||N||* >= t. A face counts when its plane's nearest
    # point is on it. Where there are many nearest points, one of them is on the face if an edge is as close.
    normals = np.array([face.normal for face in container.faces])
    vertices = np.array([face.vertices[0] for face in container.faces], dtype=float)
    on_plane, to_plane = norm.plane_distance(points, normals, vertices)
    bounds = np.cumsum([0, *(len(face.edges[0]) for face in container.faces)])
    to_face_edges = np.minimum.reduceat(to_edge, bounds[:-1], axis=1)
    tolerances = np.array([face.tolerance for face in container.faces])
    at_face, face = np.nonzero(to_plane < radius + 2 * reach)
    on_face = container.faces_contain(on_plane[at_face, face], face)
    on_face |= to_face_edges[at_face, face] <= to_plane[at_face, face] + 1e-4 * tolerances[face]
    at_face, face = at_face[on_face], face[on_face]
    sides = np.sign(((points[at_face] - vertices[face]) * normals[face]).sum(axis=1))
    face_normals = sides[:, None] * normals[face] / norm.dual(normals[face])[:, None]
    face_slacks = to_plane[at_face, face] - radius

    # The rows of A v <= b, where v holds the steps of the points, then the step of t.
    pairs = len(first)
    boundary = np.concatenate([at_edge, at_face])  # the point of every boundary row
    boundary_normals = np.concatenate([edge_normals, face_normals])
    rows = np.concatenate(
        [
            np.repeat(np.arange(pairs), 3),
            np.repeat(np.arange(pairs), 3),
            np.repeat(pairs + np.arange(len(boundary)), 3),
            np.arange(pairs + len(boundary)),
        ]
    )
    columns = np.concatenate(
        [
            (3 * first[:, None] + np.arange(3)).ravel(),
            (3 * second[:, None] + np.arange(3)).ravel(),
            (3 * boundary[:, None] + np.arange(3)).ravel(),
            np.full(pairs + len(boundary), 3 * p),
        ]
    )
    entries = np.concatenate(
        [
            -pair_normals.ravel(),
            pair_normals.ravel(),
            -boundary_normals.ravel(),
            np.full(pairs, 2.0),
            np.ones(len(boundary)),
        ]
    )
    matrix = coo_array((entries, (rows, columns)), shape=(pairs + len(boundary), 3 * p + 1))
    right = np.concatenate([pair_slacks, edge_slacks, face_slacks]) / region

    result = linprog(
        c=np.append(np.zeros(3 * p), -1.0),
        A_ub=matrix.tocsr(),
        b_ub=right,
        bounds=[(-1, 1)] * (3 * p) + [(0, reach / region)],
        method='highs',
        options=LP_OPTIONS,
    )
    if not result.success:
        return None
    steps = region * result.x[:-1].reshape(p, 3)
    return points + steps, radius + region * float(result.x[-1])


def polish(points: np.ndarray, container: Container, norm: Norm) -> tuple[np.ndarray, float]:
    """
    Repeat linear programs from a feasible configuration. A step is accepted if D(X) grows. The trust region doubles
    when it limited an accepted step, and shrinks to a quarter after a rejected step or a failed solve.

    :param points: X, shape (p, 3), with D(X) > 0. It is not changed.
    :return: The configuration and its radius D(X) (1 - MARGIN).
    """
    radius = largest_radius(points, container, norm)
    if radius <= 0:
        raise ValueError('The polish needs a configuration with all points inside and apart.')
    region = FIRST_REGION * radius
    rejected = 0
    for _ in range(STEPS):
        reach = region * float(norm(np.ones(3)))
        solution = linear_program(points, radius, region, container, norm)
        if solution is None:
            region /= 4
        else:
            new_points, t = solution
            new_radius = largest_radius(new_points, container, norm)
            if new_radius > radius * (1 + ACCEPT):
                if t >= radius + BOX_LIMITED * reach:
                    region *= 2
                points, radius, rejected = new_points, new_radius, 0
            else:
                region /= 4
                rejected += 1
        if rejected == REJECTIONS or region < SMALLEST_REGION * radius:
            break
    return points, radius * (1 - MARGIN)
