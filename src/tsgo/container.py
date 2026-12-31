import json
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from os import PathLike
from pathlib import Path

import numpy as np

Ring = list[tuple[float, float, float]]  # p points of [x_1, ..., x_d] in order around the polygon
TOLERANCE = 1e-9  # points this close to a face's plane or edges count as on them, relative to the face's size
# A barycentric coordinate this small leaves open which side of a tetrahedron a point is on. It only has to cover
# rounding. It must be far below TOLERANCE, or points just off a corner are undecided from every origin.
SIDE_TOLERANCE = 1e-12


def _along_edges(
    points: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The nearest point on every edge to every point.

    :return: Two arrays with a row per point and a column per edge: how far along the edge its nearest point is, from 0
        at the start to 1 at the end, and the distance to it.
    """
    edges = ends - starts
    gaps = points[:, None] - starts
    along = np.clip((gaps * edges).sum(axis=2) / (edges * edges).sum(axis=1), 0, 1)
    return along, np.linalg.norm(gaps - along[:, :, None] * edges, axis=2)


def _area_vector(ring: Ring) -> np.ndarray:
    """
    The vector whose length is the area inside a flat ring. It points the way the right-hand rule gives for the ring as
    a whole, even where single corners turn the other way.
    """
    corners = np.array(ring, dtype=float) - ring[0]
    return np.cross(corners, np.roll(corners, -1, axis=0)).sum(axis=0) / 2


def _between_layers(
    x: np.ndarray, y: np.ndarray, edges: np.ndarray, tolerance: np.ndarray | float
) -> np.ndarray:
    """
    The point-in-polygon test on layers of edges: whether each (x, y) is between a layer where the line at height y
    enters the polygon and the next, where it leaves. That is, whether the last layer to the left of the point has an
    even number.

    :param x: Shape (n,).
    :param y: Shape (..., n), for several heights per x.
    :param edges: Rows y_low, y_high, x_low, slope and layer number. Shape (5, m) for one polygon for all points, or
        (5, n, m) for one polygon per point.
    :param tolerance: One number, or shape (n,).
    :return: Shape (..., n).
    """
    y_low, y_high, x_low, slope, layer = edges
    y = y[..., None]  # against every edge
    found = (y_low <= y) & (y <= y_high)
    gap = x[:, None] - (x_low + slope * (y - y_low))
    # On the edge, allowing for the small shift in y, which moves the edge sideways.
    near = np.abs(gap) <= np.asarray(tolerance)[..., None] * (1 + np.abs(slope))
    passed = np.where(found & (gap > 0), layer, -1).max(axis=-1)  # the last layer left of the point
    return ~(found & near).any(axis=-1) & (passed % 2 == 0)


@dataclass
class Face:
    vertices: Ring  # The vertices of the face in 3D space
    holes: list[Ring] = field(default_factory=list)
    description: str = ''
    normal: np.ndarray = field(init=False, repr=False, compare=False)

    @cached_property
    def tolerance(self) -> float:
        """
        TOLERANCE times the diagonal of the face's bounding box. Computed on first use, then stored.
        """
        size = np.linalg.norm(np.ptp(np.array(self.vertices, dtype=float), axis=0))
        return TOLERANCE * float(size)

    @cached_property
    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The start and the end of every edge, including the edges of holes. Computed on first use, then stored.
        """
        rings = [np.array(ring, dtype=float) for ring in (self.vertices, *self.holes)]
        return np.concatenate(rings), np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])

    @cached_property
    def _layers(self) -> tuple[int, int, list[list[tuple[float, float, float, float]]]]:
        """
        The face in 2D, with its edges sorted into layers. Computed on first use, then stored.

        A horizontal line from the left enters the polygon, leaves it, enters again, and so on. An edge hides another if
        it is to its left at some height. Layer 0 holds the edges that nothing hides, layer 1 those hidden only by layer
        0, and so on. Lines then enter the polygon at layers 0, 2, 4, ... and leave it at layers 1, 3, 5, ...

        :return: The two coordinates that are kept, and the layers. Each layer lists its edges from bottom to top as
            (y_low, y_high, x_low, slope), so an edge is at x = x_low + slope * (y - y_low).
        """
        # Drop the coordinate where the normal is largest, which flattens the face to 2D without collapsing it.
        i, j = (int(axis) for axis in np.argsort(np.abs(self.normal))[:2])

        edges = []
        for ring in (self.vertices, *self.holes):
            for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
                (y_low, x_low), (y_high, x_high) = sorted([(a[j], a[i]), (b[j], b[i])])
                # Horizontal edges are left out, because a horizontal line does not cross them.
                if y_high - y_low > self.tolerance:
                    edges.append((y_low, y_high, x_low, (x_high - x_low) / (y_high - y_low)))

        def hides(
            front: tuple[float, float, float, float],
            back: tuple[float, float, float, float],
        ) -> bool:
            low, high = max(front[0], back[0]), min(front[1], back[1])
            if high - low <= self.tolerance:
                return False  # no shared heights
            # Edges do not cross, so whichever is to the left at one shared height is to the left at all of them.
            y = (low + high) / 2
            return front[2] + front[3] * (y - front[0]) < back[2] + back[3] * (y - back[0])

        layers = []
        while edges:
            layer = [edge for edge in edges if not any(hides(other, edge) for other in edges)]
            if not layer:
                raise ValueError('Some edges of the face cross each other.')
            layers.append(sorted(layer))
            edges = [edge for edge in edges if edge not in layer]
        return i, j, layers

    @cached_property
    def _layer_edges(self) -> np.ndarray:
        """
        The edges of all layers in one array, with rows y_low, y_high, x_low, slope and the number of the edge's layer.
        Computed on first use, then stored.
        """
        _, _, layers = self._layers
        return np.array([(*edge, k) for k, layer in enumerate(layers) for edge in layer]).T

    def on_plane(self, points: np.ndarray) -> np.ndarray | bool:
        """
        Whether points lie on the face's plane, up to rounding. The normal has length 1, so its dot product with the
        vector from a vertex to a point is the point's signed distance from the plane.

        :param points: One point, shape (3,), or several, shape (n, 3).
        :return: For each point, True if it is on the plane, whether or not it is on the face itself. A bool for one
            point, otherwise an array of shape (n,).
        """
        points = np.asarray(points, dtype=float)
        distances = (np.atleast_2d(points) - self.vertices[0]) @ np.array(self.normal)
        result = np.abs(distances) <= self.tolerance
        return bool(result[0]) if points.ndim == 1 else result

    def on_edge(self, points: np.ndarray) -> np.ndarray | bool:
        """
        Whether points lie on an edge of the face, up to rounding. Vertices and the edges of holes count.

        :param points: One point, shape (3,), or several, shape (n, 3).
        :return: For each point, True if it is on an edge or vertex. A bool for one point, otherwise an array of shape
            (n,).
        """
        points = np.asarray(points, dtype=float)
        _, distances = _along_edges(np.atleast_2d(points), *self.edges)
        result = distances.min(axis=1) <= self.tolerance
        return bool(result[0]) if points.ndim == 1 else result

    def contains(self, points: np.ndarray) -> np.ndarray | bool:
        """
        Whether points lie strictly inside the face. Points off the face's plane, on an edge or vertex, or in a hole,
        are not inside.

        Uses the layers of Wang, Li and Wu, "2D point-in-polygon test by classifying edges into layers", Computers &
        Graphics 29 (2005) 427-439, in a simplified form.

        :param points: One point, shape (3,), or several, shape (n, 3).
        :return: For each point, True if it is strictly inside the face. A bool for one point, otherwise an array of
            shape (n,).
        """
        points = np.asarray(points, dtype=float)
        many = np.atleast_2d(points)
        # Flattening drops a coordinate, so a point off the plane could land inside the polygon. Rule those out first.
        result = self.on_plane(many)
        if result.any():
            i, j, _ = self._layers
            x, y = many[result, i], many[result, j]
            # Test just below and just above the point. If it is on a horizontal edge or a vertex, one of the two fails.
            shifted = y + np.array([[-self.tolerance], [self.tolerance]])
            result[result] = _between_layers(x, shifted, self._layer_edges, self.tolerance).all(
                axis=0
            )
        return bool(result[0]) if points.ndim == 1 else result

    def _problems(self) -> list[str]:
        """
        What is wrong with the way the face is specified, in words. An empty list means that the face is fine.
        """
        for ring in (self.vertices, *self.holes):
            if len(ring) < 3:
                return ['a ring has fewer than 3 vertices']
            corners = np.array(ring, dtype=float)
            before = corners - np.roll(corners, 1, axis=0)
            after = np.roll(corners, -1, axis=0) - corners
            longest = np.linalg.norm([before, after], axis=2).max(axis=0)
            # The cross product is the longer edge times how far the corner is from being straight.
            straight = np.linalg.norm(np.cross(before, after), axis=1) <= self.tolerance * longest
            if straight.any():
                return [
                    f'vertex {corners[k].tolist()} is on a line with its neighbors'
                    for k in np.flatnonzero(straight)
                ]

        problems = []
        starts, ends = self.edges
        problems += [
            f'vertex {v.tolist()} is off the plane of the first three'
            for v in starts
            if not self.on_plane(v)
        ]
        if _area_vector(self.vertices) @ self.normal <= 0:
            problems.append('the first three vertices turn the opposite way to the whole ring')
        for hole in self.holes:
            if _area_vector(hole) @ _area_vector(self.vertices) >= 0:
                problems.append(
                    f'the hole starting at {hole[0]} runs the same way as the outer ring'
                )

        # Entry (e, f) is positive or negative by the side of edge e on which edge f starts or ends. Two edges cross
        # when each has its ends on opposite sides of the other.
        side_of_start, side_of_end = (
            np.cross((ends - starts)[:, None], x - starts[:, None]) @ self.normal
            for x in (starts, ends)
        )
        splits = side_of_start * side_of_end < 0
        # Entry (v, e) is whether vertex v is on edge e but not at either end. Two corners may meet at the same point.
        touches = _along_edges(starts, starts, ends)[1] <= self.tolerance
        for x in (starts, ends):
            touches &= np.linalg.norm(starts[:, None] - x, axis=2) > self.tolerance
        for e, f in np.argwhere(np.triu(splits & splits.T)):
            problems.append(
                f'the edges starting at {starts[e].tolist()} and {starts[f].tolist()} cross'
            )
        for v, e in np.argwhere(touches):
            problems.append(
                f'vertex {starts[v].tolist()} is on the edge starting at {starts[e].tolist()}'
            )
        return problems


class Container:
    def __init__(self, faces: list[Face], description: str | None = None) -> None:
        self.faces = faces
        self.description = description
        self._compute_normals()
        self._validate()

    def _compute_normals(self) -> None:
        """
        Compute the inward normal vectors for all faces in the container and store them in the respective Face
        instances. The vertices are ordered around the polygon so that the right-hand rule fully determines the normal
        vector.
        """

        def _compute_normal(vertices: Ring) -> tuple[float, float, float]:
            # Compute the normal vector for a single face using the right-hand rule
            v1 = np.array(vertices[0], dtype=float)
            v2 = np.array(vertices[1], dtype=float)
            v3 = np.array(vertices[2], dtype=float)
            normal = np.cross(v2 - v1, v3 - v1)
            normal /= np.linalg.norm(normal)  # normalize the normal vector
            return tuple(normal)

        for face in self.faces:
            face.normal = _compute_normal(face.vertices)

    @cached_property
    def volume(self) -> float:
        """
        The volume of the container. It is negative if the normals point out of the container instead of into it.
        """
        # Each face adds the signed volume of the pyramid between it and the point (0, 0, 0).
        pyramids = [
            np.dot(
                face.vertices[0], sum(_area_vector(ring) for ring in (face.vertices, *face.holes))
            )
            / 3
            for face in self.faces
        ]
        return -float(sum(pyramids))

    def _validate(self) -> None:
        """
        Check that the faces are specified correctly, because contains relies on it. Runs whenever a container is built.
          - no ring has three vertices in a row on one line
          - every face is flat
          - the first three vertices of a face turn the same way as its whole outer ring, and its holes run opposite
          - the edges of a face do not cross, and they only touch at vertices
          - the faces close up: every edge is shared by two faces, which run along it in opposite directions
          - the normals point into the container

        Whether two different faces pass through each other is not checked.

        :raises ValueError: If anything is wrong. The message lists every problem found.
        """
        problems = [
            f'face {f} {face.description!r}: {problem}'
            for f, face in enumerate(self.faces)
            for problem in face._problems()
        ]

        starts = np.concatenate([face.edges[0] for face in self.faces])
        ends = np.concatenate([face.edges[1] for face in self.faces])
        tolerance = max(face.tolerance for face in self.faces)
        # Neighboring faces list the same vertex separately. Keep the first copy of each.
        same = np.linalg.norm(starts[:, None] - starts, axis=2) <= tolerance
        vertices = starts[np.unique(same.argmax(axis=1))]
        # One long edge can run along several short ones, so cut every edge at the vertices that lie on it.
        along, distances = _along_edges(vertices, starts, ends)
        pieces = Counter()
        for e in range(len(starts)):
            on_edge = np.flatnonzero(distances[:, e] <= tolerance)
            pieces.update(pairwise(on_edge[np.argsort(along[on_edge, e])].tolist()))
        # Every piece has to be used equally often in both directions.
        unmatched = {
            tuple(sorted(piece)) for piece in pieces if pieces[piece] != pieces[piece[::-1]]
        }
        for a, b in sorted(unmatched):
            problems.append(
                f'the faces do not match along {vertices[a].tolist()} to {vertices[b].tolist()}'
            )

        if not problems and self.volume <= 0:
            problems.append(
                'the normals point out of the container, so every ring has to be reversed'
            )
        if problems:
            raise ValueError('The container is not valid:\n  ' + '\n  '.join(problems))

    @cached_property
    def _planes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The planes of all faces as arrays, so that they can be checked at once: a point x is on the plane of face f when
        |normals[f] @ x - offsets[f]| <= tolerances[f]. Computed on first use, then stored.
        """
        normals = np.array([face.normal for face in self.faces])
        offsets = np.array([np.dot(face.normal, face.vertices[0]) for face in self.faces])
        return normals, offsets, np.array([face.tolerance for face in self.faces])

    @cached_property
    def _tetrahedra(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        The signed tetrahedra, built from each of two origins. Computed on first use, then stored.

        Every ring is cut into a fan of triangles (a, b, c) from its first vertex, and each triangle is joined to the
        origin. A point x is then origin + u (a - origin) + v (b - origin) + w (c - origin), and it is inside the
        tetrahedron when u, v and w are positive and add up to less than 1.

        :return: For each origin: the origin, the matrices that turn x - origin into (u, v, w), the signs of the
            tetrahedra, and the index of the face each one comes from.
        """
        triangles, faces = [], []
        for f, face in enumerate(self.faces):
            for ring in (face.vertices, *face.holes):
                for b, c in pairwise(ring[1:]):
                    triangles.append((ring[0], b, c))
                    faces.append(f)
        triangles, faces = np.array(triangles, dtype=float), np.array(faces)

        low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        span = (high - low).max()
        # Outside the container, with uneven numbers so that the origins do not line up with its edges.
        origins = [
            low - span * np.array([0.5137, 0.4231, 0.3719]),
            high + span * np.array([0.3613, 0.5297, 0.4471]),
        ]

        tetrahedra = []
        for origin in origins:
            # One matrix per triangle, with columns a - origin, b - origin and c - origin.
            corners = (triangles - origin).transpose(0, 2, 1)
            volumes = np.linalg.det(corners)  # 6 times the signed volumes
            keep = np.abs(volumes) > 1e-12 * span**3  # flat tetrahedra hold no points
            # The vertex order gives inward normals, so a face on the far side of the container from the origin has a
            # negative volume. The minus sign makes it count +1.
            signs = -np.sign(volumes[keep]).astype(int)
            tetrahedra.append((origin, np.linalg.inv(corners[keep]), signs, faces[keep]))
        return tetrahedra

    @cached_property
    def _face_layers(self) -> tuple[np.ndarray, np.ndarray]:
        """
        The layer edges of all faces in one array of shape (5, faces, edges), and the two coordinates that each face
        keeps, shape (faces, 2). A face with fewer edges is filled up with edges that no height reaches. Computed on
        first use, then stored.
        """
        most = max(face._layer_edges.shape[1] for face in self.faces)
        edges = np.zeros((5, len(self.faces), most))
        edges[0] = 1  # y_low above y_high = 0, so no height is between them
        for f, face in enumerate(self.faces):
            edges[:, f, : face._layer_edges.shape[1]] = face._layer_edges
        return edges, np.array([face._layers[:2] for face in self.faces])

    def faces_contain(
        self, points: np.ndarray, faces: np.ndarray, narrowing: float = 1.0
    ) -> np.ndarray:
        """
        Face.contains for many pairs of a point and a face at once: whether point k lies strictly inside face number
        faces[k].

        :param points: Shape (k, 3).
        :param faces: The face of every point, shape (k,).
        :param narrowing: A factor on the faces' tolerances. A small one counts points near an edge as inside.
        :return: Shape (k,).
        """
        normals, offsets, tolerances = self._planes
        tolerance = narrowing * tolerances[faces]
        on_plane = np.abs((points * normals[faces]).sum(axis=1) - offsets[faces]) <= tolerance
        edges, axes = self._face_layers
        rows = np.arange(len(points))
        x, y = points[rows, axes[faces, 0]], points[rows, axes[faces, 1]]
        shifted = y + np.stack([-tolerance, tolerance])
        return on_plane & _between_layers(x, shifted, edges[:, faces], tolerance).all(axis=0)

    def contains(self, points: np.ndarray) -> np.ndarray | bool:
        """
        Whether points lie strictly inside the container. Points on a face, edge or vertex are outside.

        Uses the signed tetrahedra of Feito and Torres, "Inclusion test for general polyhedra", Computers & Graphics 21
        (1997) 23-30. Each triangle of the surface spans a tetrahedron with a fixed origin, counted +1 or -1 by the way
        the triangle faces. The signs of the tetrahedra that hold a point add up to 1 inside the container and 0
        outside.

        :param points: One point, shape (3,), or several, shape (n, 3).
        :return: For each point, True if it is strictly inside the container. A bool for one point, otherwise an array
            of shape (n,).
        """
        points = np.asarray(points, dtype=float)
        many = np.atleast_2d(points)

        # On the boundary? Only the faces whose plane holds a point need a closer look.
        normals, offsets, tolerances = self._planes
        on_plane = np.abs(many @ normals.T - offsets) <= tolerances
        on_boundary = np.zeros(len(many), dtype=bool)
        for f in np.flatnonzero(on_plane.any(axis=0)):
            held = np.flatnonzero(on_plane[:, f])
            face = self.faces[f]
            on_boundary[held] |= face.contains(many[held]) | face.on_edge(many[held])

        result = np.zeros(len(many), dtype=bool)
        left = np.flatnonzero(~on_boundary)  # the points still to be decided
        for origin, inverses, signs, faces in self._tetrahedra:
            if not left.size:
                break
            # (u, v, w) for every point and tetrahedron
            coordinates = np.einsum('tij,nj->nti', inverses, many[left] - origin)
            # Leave out tetrahedra whose triangle is between the origin and the point. Also leave out faces whose plane
            # holds the point: the point is not on the face itself, so its tetrahedra add up to 0.
            candidates = (coordinates.sum(axis=2) < 1) & ~on_plane[left][:, faces]
            smallest = coordinates.min(axis=2)
            # On a side of a tetrahedron the count is unclear, so those points use the other origin.
            unclear = (candidates & (np.abs(smallest) <= SIDE_TOLERANCE)).any(axis=1)
            counts = ((candidates & (smallest > 0)) * signs).sum(axis=1)
            result[left[~unclear]] = counts[~unclear] == 1
            left = left[unclear]
        if left.size:
            raise RuntimeError(
                f'The point {many[left[0]]} is on the side of a tetrahedron from both origins.'
            )
        return bool(result[0]) if points.ndim == 1 else result

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Pick random points strictly inside the container, each part of it being as likely as any other of the same
        volume. Points are drawn from the bounding box, and those outside the container are thrown away.

        :param n: The number of points.
        :param rng: The random generator. The same seed gives the same points.
        :return: The points, one per row.
        """
        vertices = np.concatenate([face.edges[0] for face in self.faces])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        points = np.empty((0, 3))
        while len(points) < n:
            # As many as are still missing, so that no more random numbers are used than one point at a time would.
            drawn = rng.uniform(low, high, size=(n - len(points), 3))
            points = np.concatenate([points, drawn[self.contains(drawn)]])
        return points

    @classmethod
    def from_json(cls, path: str | PathLike[str]) -> 'Container':
        """
        Load a Container instance from a JSON file.

        :param path: The path to the JSON file containing the container data.
        :return: A Container instance loaded from the JSON file.
        """
        data = json.loads(Path(path).read_text())
        faces = [Face(**face_data) for face_data in data['faces']]
        return cls(faces, data.get('description'))
