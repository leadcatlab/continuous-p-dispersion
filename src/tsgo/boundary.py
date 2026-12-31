"""
The signed distance s from a point to the boundary of a container, in any norm: positive inside, negative outside. The
boundary violation of a ball of radius D is max(0, D - s)^2.
"""

from itertools import pairwise

import numpy as np

from tsgo.container import Container
from tsgo.norms import Norm

ROUNDING = 1e-4  # a face's tolerance times this is the size of rounding errors


def signed_distance(
    points: np.ndarray, container: Container, norm: Norm
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The distance from every point to the boundary, with a nearest boundary point and the gradient of s.

    A face is at the distance of its plane when the nearest point of the plane is on the face, and otherwise at the
    distance of its nearest edge. Where a face is at the distance of its plane, the gradient is that of the plane
    distance, sign(h) N / ||N||*, also when the point found is on an edge: a norm with flat sides can have many nearest
    points. Elsewhere the nearest point is on an edge or a vertex, and the gradient is that of the norm.

    :param points: The points, shape (n, 3).
    :param container: The container.
    :param norm: The norm that distances are measured in.
    :return: s with shape (n,), the nearest points with shape (n, 3), and the gradients of s with shape (n, 3). The
        gradient holds where s is differentiable, which is almost everywhere.
    """
    faces = container.faces
    starts = np.concatenate([face.edges[0] for face in faces])
    ends = np.concatenate([face.edges[1] for face in faces])
    normals = np.array([face.normal for face in faces])
    vertices = np.array([face.vertices[0] for face in faces], dtype=float)
    tolerances = np.array([face.tolerance for face in faces])
    # Distances this close are equal up to rounding. It has to be far below the tolerances: the gradient of a face that
    # is only nearly the closest is wrong, and it makes a line search fail.
    rounding = ROUNDING * tolerances
    rows = np.arange(len(points))

    # The nearest edge of every face.
    along, to_edge = norm.edge_distance(points, starts, ends)
    bounds = np.cumsum([0, *(len(face.edges[0]) for face in faces)])
    edge = np.stack(
        [low + to_edge[:, low:high].argmin(axis=1) for low, high in pairwise(bounds)], axis=1
    )
    to_face = to_edge[rows[:, None], edge]
    along = along[rows[:, None], edge]
    nearest = starts[edge] + along[..., None] * (ends - starts)[edge]

    # The plane is closer than the edges if its nearest point is on the face. Only test the faces that could be closest.
    on_plane, to_plane = norm.plane_distance(points, normals, vertices)
    could_improve = (to_plane < to_face - rounding) & (
        to_plane <= to_face.min(axis=1, keepdims=True) + rounding
    )
    i, f = np.nonzero(could_improve)
    # Only up to rounding: a point near an edge but left out would be given the distance to the edge, which under l1
    # and l-inf is too large by about as much as it is from the edge.
    hit = container.faces_contain(on_plane[i, f], f, ROUNDING)
    i, f = i[hit], f[hit]
    to_face[i, f] = to_plane[i, f]
    nearest[i, f] = on_plane[i, f]

    distances = to_face.min(axis=1)
    # The closest face. Where several are equally close, one that is at the distance of its plane goes first.
    flat = to_face <= to_plane + rounding
    preferred = flat & (to_face <= distances[:, None] + rounding)
    key = np.where(preferred.any(axis=1, keepdims=True) & ~preferred, np.inf, to_face)
    face = key.argmin(axis=1)
    nearest = nearest[rows, face]

    inside = np.where(container.contains(points), 1.0, -1.0)

    # On an edge or a vertex.
    best = edge[rows, face]
    gradients = inside[:, None] * norm.edge_gradient(
        points - nearest, (ends - starts)[best], along[rows, face]
    )

    # At the distance of a plane. A point on the face itself has h = 0, where s increases along N.
    normal = normals[face]
    heights = ((points - vertices[face]) * normal).sum(axis=1)
    side = np.where(distances <= tolerances[face], 1.0, inside * np.sign(heights))
    of_plane = side[:, None] * normal / norm.dual(normal)[:, None]
    gradients = np.where(flat[rows, face][:, None], of_plane, gradients)

    return inside * distances, nearest, gradients
