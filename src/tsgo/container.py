import json
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from math import inf
from os import PathLike
from pathlib import Path

import numpy as np

Ring = list[tuple[float, float, float]]  # p points of [x_1, ..., x_d] in order around the polygon
TOLERANCE = 1e-9  # points this close to a face's plane or edges count as on them, relative to the face's size


def _along_edges(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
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


@dataclass
class Face:
    vertices: Ring  # The vertices of the face in 3D space
    holes: list[Ring] = field(default_factory=list)
    description: str = ''
    normal: np.ndarray = field(init=False, repr=False, compare=False)

    @cached_property
    def _tolerance(self) -> float:
        """
        TOLERANCE times the diagonal of the face's bounding box. Computed on first use, then stored.
        """
        size = np.linalg.norm(np.ptp(np.array(self.vertices, dtype=float), axis=0))
        return TOLERANCE * float(size)

    @cached_property
    def _edges(self) -> tuple[np.ndarray, np.ndarray]:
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
                if y_high - y_low > self._tolerance:
                    edges.append((y_low, y_high, x_low, (x_high - x_low) / (y_high - y_low)))

        def hides(front, back) -> bool:
            low, high = max(front[0], back[0]), min(front[1], back[1])
            if high - low <= self._tolerance:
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

    def on_plane(self, point: np.ndarray) -> bool:
        """
        Whether a point lies on the face's plane, up to rounding. The normal has length 1, so its dot product with the
        vector from a vertex to the point is the point's signed distance from the plane.

        :param point: The point to test, in 3D.
        :return: True if the point is on the plane, whether or not it is on the face itself.
        """
        distance = sum(
            n * (float(p) - v) for n, p, v in zip(self.normal, point, self.vertices[0], strict=True)
        )
        return bool(abs(distance) <= self._tolerance)

    def on_edge(self, point: np.ndarray) -> bool:
        """
        Whether a point lies on an edge of the face, up to rounding. Vertices and the edges of holes count.

        :param point: The point to test, in 3D.
        :return: True if the point is on an edge or vertex.
        """
        _, distances = _along_edges(np.asarray(point, dtype=float)[None], *self._edges)
        return bool(distances.min() <= self._tolerance)

    def contains(self, point: np.ndarray) -> bool:
        """
        Whether a point lies strictly inside the face. Points off the face's plane, on an edge or vertex, or in a hole,
        are not inside.

        Uses the layers of Wang, Li and Wu, "2D point-in-polygon test by classifying edges into layers", Computers &
        Graphics 29 (2005) 427-439, in a simplified form.

        :param point: The point to test, in 3D.
        :return: True if the point is strictly inside the face.
        """
        # Flattening drops a coordinate, so a point off the plane could land inside the polygon. Rule those out first.
        if not self.on_plane(point):
            return False
        i, j, _ = self._layers
        x, y = float(point[i]), float(point[j])
        # Test just below and just above the point. If it is on a horizontal edge or a vertex, one of the two fails.
        return all(
            self._between_layers(x, y + shift) for shift in (-self._tolerance, self._tolerance)
        )

    def _between_layers(self, x: float, y: float) -> bool:
        """
        Whether (x, y) is between a layer where the line at height y enters the polygon and the next, where it leaves.
        """
        _, _, layers = self._layers
        passed = -1  # the last layer known to be left of the point
        first, last = 0, len(layers) - 1  # the layers still to search
        while first <= last:
            middle = (first + last) // 2
            # The nearest layer at or before the middle that has an edge at this height.
            for k in range(middle, first - 1, -1):
                edge = bisect_right(layers[k], (y, inf)) - 1  # the last edge starting at or below y
                if edge >= 0 and y <= layers[k][edge][1]:
                    break
            else:
                first = middle + 1
                continue
            y_low, _, x_low, slope = layers[k][edge]
            gap = x - (x_low + slope * (y - y_low))
            if abs(gap) <= self._tolerance * (1 + abs(slope)):
                return False  # on the edge, allowing for the small shift in y, which moves the edge sideways
            if gap > 0:
                passed, first = k, middle + 1
            else:
                last = k - 1
        return passed % 2 == 0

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
            straight = np.linalg.norm(np.cross(before, after), axis=1) <= self._tolerance * longest
            if straight.any():
                return [
                    f'vertex {corners[k].tolist()} is on a line with its neighbors'
                    for k in np.flatnonzero(straight)
                ]

        problems = []
        starts, ends = self._edges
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
        touches = _along_edges(starts, starts, ends)[1] <= self._tolerance
        for x in (starts, ends):
            touches &= np.linalg.norm(starts[:, None] - x, axis=2) > self._tolerance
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
    def __init__(self, faces: list[Face], description: str | None = None):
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

        starts = np.concatenate([face._edges[0] for face in self.faces])
        ends = np.concatenate([face._edges[1] for face in self.faces])
        tolerance = max(face._tolerance for face in self.faces)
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
        return normals, offsets, np.array([face._tolerance for face in self.faces])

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

    def contains(self, point: np.ndarray) -> bool:
        """
        Whether a point lies strictly inside the container. Points on a face, edge or vertex are outside.

        Uses the signed tetrahedra of Feito and Torres, "Inclusion test for general polyhedra", Computers & Graphics 21
        (1997) 23-30. Each triangle of the surface spans a tetrahedron with a fixed origin, counted +1 or -1 by the way
        the triangle faces. The signs of the tetrahedra that hold the point add up to 1 inside the container and 0
        outside.

        :param point: The point to test, in 3D.
        :return: True if the point is strictly inside the container.
        """
        point = np.asarray(point, dtype=float)

        # On the boundary? Only the faces whose plane holds the point need a closer look.
        normals, offsets, tolerances = self._planes
        on_plane = np.abs(normals @ point - offsets) <= tolerances
        for f in np.flatnonzero(on_plane):
            if self.faces[f].contains(point) or self.faces[f].on_edge(point):
                return False

        for origin, inverses, signs, faces in self._tetrahedra:
            coordinates = inverses @ (point - origin)  # (u, v, w) for every tetrahedron
            # Leave out tetrahedra whose triangle is between the origin and the point. Also leave out faces whose plane
            # holds the point: the point is not on the face itself, so its tetrahedra add up to 0.
            candidates = (coordinates.sum(axis=1) < 1) & ~on_plane[faces]
            smallest = coordinates.min(axis=1)
            if np.any(candidates & (np.abs(smallest) <= TOLERANCE)):
                continue  # on a side of a tetrahedron, where the count is unclear, so use the other origin
            return bool(signs[candidates & (smallest > 0)].sum() == 1)
        raise RuntimeError(f'The point {point} is on the side of a tetrahedron from both origins.')

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Pick random points strictly inside the container, each part of it being as likely as any other of the same
        volume. Points are drawn from the bounding box, and those outside the container are thrown away.

        :param n: The number of points.
        :param rng: The random generator. The same seed gives the same points.
        :return: The points, one per row.
        """
        vertices = np.concatenate([face._edges[0] for face in self.faces])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        points = []
        while len(points) < n:
            point = rng.uniform(low, high)
            if self.contains(point):
                points.append(point)
        return np.array(points).reshape(n, 3)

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
