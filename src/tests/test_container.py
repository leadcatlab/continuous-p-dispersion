"""
Tests for tsgo.container, on the 13 containers in data/containers and on small shapes made for one case each.

The reference answers do not come from the code under test: Face.contains is compared with a plain crossing count over
all edges, and Container.contains with counting the faces that random rays cross.
"""

import json
from itertools import pairwise
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tsgo.container import Container, Face

DATA = Path(__file__).parents[2] / 'data' / 'containers'
NAMES = sorted(path.stem for path in DATA.glob('*.json'))


@pytest.fixture(scope='module', params=NAMES)
def container(request) -> Container:
    return Container.from_json(DATA / f'{request.param}.json')


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# Helpers


def rings(face: Face) -> list[np.ndarray]:
    return [np.array(ring, dtype=float) for ring in (face.vertices, *face.holes)]


def edges(face: Face):
    for ring in rings(face):
        yield from zip(ring, np.roll(ring, -1, axis=0), strict=True)


def box(container: Container) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.concatenate([ring for face in container.faces for ring in rings(face)])
    return vertices.min(axis=0), vertices.max(axis=0)


def distance_to_edges(face: Face, x: np.ndarray) -> float:
    def distance(a, b):
        t = np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(x - a - t * (b - a))

    return min(distance(a, b) for a, b in edges(face))


def on_boundary(container: Container, x: np.ndarray) -> bool:
    return any(
        face.on_plane(x) and (face.contains(x) or face.on_edge(x)) for face in container.faces
    )


def on_face_by_crossings(face: Face, x: np.ndarray) -> bool:
    """Whether x, on the face's plane and off its edges, is in the face: count the edges to its right."""
    i, j = np.argsort(np.abs(face.normal))[:2]
    crossed = 0
    for a, b in edges(face):
        if (a[j] > x[j]) != (b[j] > x[j]):
            crossed += x[i] < a[i] + (x[j] - a[j]) * (b[i] - a[i]) / (b[j] - a[j])
    return crossed % 2 == 1


def inside_by_rays(container: Container, x: np.ndarray, rng: np.random.Generator) -> bool:
    """Whether x, off the boundary, is inside: count the faces that 5 random rays cross and take the majority."""
    votes = 0
    for direction in rng.normal(size=(5, 3)):
        crossed = 0
        for face in container.faces:
            t = np.dot(face.normal, face.vertices[0] - x) / np.dot(face.normal, direction)
            crossed += t > 0 and on_face_by_crossings(face, x + t * direction)
        votes += crossed % 2
    return votes >= 3


def points_on_plane(face: Face, low, high, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random points of the box from low to high, moved onto the face's plane."""
    normal, points = np.array(face.normal), rng.uniform(low, high, (n, 3))
    return points - ((points - face.vertices[0]) @ normal)[:, None] * normal


def flat_face(ring, *holes) -> Face:
    """A face in the plane z = 0, whose normal is (0, 0, 1) or (0, 0, -1) by the turn at its second vertex."""
    face = Face([(x, y, 0.0) for x, y in ring], [[(x, y, 0.0) for x, y in hole] for hole in holes])
    (ax, ay), (bx, by), (cx, cy) = ring[:3]
    turn = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
    face.normal = (0.0, 0.0, float(np.sign(turn)))
    return face


def faces_of(name: str) -> list[dict]:
    return json.loads((DATA / f'{name}.json').read_text())['faces']


def build(faces: list[dict]) -> Container:
    return Container([Face(**face) for face in faces])


SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4)]


# Loading and geometry


def test_all_containers_are_there():
    assert len(NAMES) == 13


@pytest.mark.parametrize(
    ('name', 'volume'), [('cube', 1), ('tetrahedron', sqrt(2) / 12), ('h_box', 7)]
)
def test_known_volumes(name, volume):
    assert Container.from_json(DATA / f'{name}.json').volume == pytest.approx(volume)


def test_normals_have_length_1_and_point_inward(container, rng):
    low, high = box(container)
    step = 1e-6 * np.linalg.norm(high - low)
    for face in container.faces:
        normal = np.array(face.normal)
        assert np.linalg.norm(normal) == pytest.approx(1)
        corners = rings(face)[0]
        points = points_on_plane(face, corners.min(axis=0), corners.max(axis=0), 200, rng)
        tested = [x for x in points if face.contains(x) and distance_to_edges(face, x) > 10 * step]
        for x in tested[:3]:
            assert container.contains(x + step * normal)
            assert not container.contains(x - step * normal)


def test_whole_number_coordinates():
    faces = [
        {'vertices': [[int(x) for x in v] for v in face['vertices']]} for face in faces_of('h_box')
    ]
    container = build(faces)
    assert container.volume == pytest.approx(7)
    assert container.contains((0.5, 0.5, 0.5))


# Face.contains


def test_face_contains_matches_crossing_count(container, rng):
    low, high = box(container)
    for face in container.faces:
        corners = np.concatenate(rings(face))
        points = [
            *points_on_plane(face, low, high, 10, rng),
            *points_on_plane(face, corners.min(axis=0), corners.max(axis=0), 30, rng),
        ]
        for x in points:
            if not face.on_edge(x):
                assert face.contains(x) == on_face_by_crossings(face, x)


def test_face_contains_matches_crossing_count_on_star_polygons(rng):
    for n in (5, 12, 40):
        for _ in range(5):
            angles = 2 * np.pi * (np.arange(n) + rng.uniform(0, 0.5, n)) / n
            radii = rng.uniform(0.6, 1, n)
            # Rounding gives many vertices at equal heights.
            ring = np.round(np.column_stack([radii * np.cos(angles), radii * np.sin(angles)]), 2)
            hole = [(0.1, 0), (0, -0.1), (-0.1, 0), (0, 0.1)]
            face = flat_face(ring.tolist(), hole)
            heights = np.concatenate([rng.uniform(-1, 1, 100), ring[:, 1], ring[:, 1]])
            for x, y in zip(rng.uniform(-1, 1, len(heights)), heights, strict=True):
                point = np.array([x, y, 0])
                if not face.on_edge(point):
                    assert face.contains(point) == on_face_by_crossings(face, point)


def test_edges_and_vertices_are_not_in_a_face(container):
    for face in container.faces:
        for a, b in edges(face):
            for t in (0, 0.5, 0.3):
                assert face.on_edge(a + t * (b - a))
                assert not face.contains(a + t * (b - a))


def test_points_off_the_plane_are_not_in_a_face(container, rng):
    # Moving along the dropped coordinate leaves the 2D point unchanged, so only the plane check can tell.
    for face in container.faces:
        corners = rings(face)[0]
        size = np.linalg.norm(np.ptp(corners, axis=0))
        shift = np.eye(3)[np.argsort(np.abs(face.normal))[2]]
        for x in points_on_plane(face, corners.min(axis=0), corners.max(axis=0), 20, rng):
            if face.contains(x):
                for distance in (1e-6, -1e-3, 0.1):
                    assert not face.contains(x + distance * size * shift)


def test_a_hole_is_not_in_the_face():
    face = flat_face(SQUARE, [(1, 1), (1, 2), (2, 2), (2, 1)])
    assert face.contains((0.5, 1.5, 0))
    assert not face.contains((1.5, 1.5, 0))
    assert not face.contains((1, 1.5, 0))  # on the hole's edge


def test_tip_of_a_sideways_notch_is_not_in_the_face():
    # Just above and just below the tip (2, 2) are both inside, because the notch is so flat.
    face = flat_face([(0, 0), (4, 0), (4, 4), (0, 4), (0, 2.1), (2, 2), (0, 1.9)])
    assert not face.contains((2, 2, 0))
    assert face.contains((2.1, 2, 0))
    assert not face.contains((1.9, 2, 0))


# Container.contains


def test_contains_matches_rays_at_random_points(container, rng):
    low, high = box(container)
    margin = 0.05 * (high - low)
    for x in rng.uniform(low - margin, high + margin, (60, 3)):
        assert container.contains(x) == inside_by_rays(container, x, rng)


def test_contains_matches_rays_at_points_lined_up_with_vertices(container, rng):
    vertices = np.concatenate([ring for face in container.faces for ring in rings(face)])
    for _ in range(60):
        x = np.array([rng.choice(vertices[:, k]) for k in range(3)])
        if not on_boundary(container, x):
            assert container.contains(x) == inside_by_rays(container, x, rng)


def test_contains_matches_rays_on_the_plane_of_a_face(container, rng):
    low, high = box(container)
    margin = 0.4 * (high - low)
    for face in container.faces:
        for x in points_on_plane(face, low - margin, high + margin, 3, rng):
            if not on_boundary(container, x):
                assert container.contains(x) == inside_by_rays(container, x, rng)


def test_contains_matches_rays_on_the_sides_of_tetrahedra(container, rng):
    for origin, *_ in container._tetrahedra:
        for face in container.faces:
            a, b = next(edges(face))
            x = origin + rng.uniform(0.6, 1.1) * (a + rng.uniform() * (b - a) - origin)
            if not on_boundary(container, x):
                assert container.contains(x) == inside_by_rays(container, x, rng)


def test_the_boundary_is_outside(container, rng):
    for face in container.faces:
        for a, b in edges(face):
            for t in (0, 0.5, 0.3):
                assert not container.contains(a + t * (b - a))
        corners = rings(face)[0]
        for x in points_on_plane(face, corners.min(axis=0), corners.max(axis=0), 10, rng):
            if face.contains(x):
                assert not container.contains(x)


def test_contains_points_just_off_a_corner():
    # Inside every face by a little more than the tolerance, near the sides of many tetrahedra from both origins.
    container = Container.from_json(DATA / 'cube.json')
    x = np.array([0.4999999984924236, 0.4999999978115493, -0.49999999814156565])
    assert container.contains(x)
    assert not container.contains(x + 4e-9 * np.sign(x))


def test_share_of_points_inside_matches_volume(container, rng):
    low, high = box(container)
    share = container.volume / np.prod(high - low)
    inside = np.mean([container.contains(x) for x in rng.uniform(low, high, (3000, 3))])
    assert abs(inside - share) <= 5 * sqrt(share * (1 - share) / 3000) + 1e-12


def test_error_when_no_origin_can_decide():
    container = Container.from_json(DATA / 'cube.json')
    first = container._tetrahedra[0]
    container._tetrahedra = [first, first]
    low, _ = box(container)
    x = low - 0.05 * (
        low - first[0]
    )  # between the origin and a corner of the cube, on the sides of tetrahedra
    assert not on_boundary(container, x)
    with pytest.raises(RuntimeError, match='both origins'):
        container.contains(x)


# Container.sample


def test_samples_are_inside(container, rng):
    points = container.sample(50, rng)
    assert points.shape == (50, 3)
    assert all(container.contains(x) for x in points)


def test_same_seed_gives_same_samples():
    container = Container.from_json(DATA / 'h_box.json')
    first, second, other = (container.sample(10, np.random.default_rng(s)) for s in (1, 1, 2))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_samples_are_spread_evenly(rng):
    # The H-box is made of 7 unit cubes, so each should get a seventh of the points.
    points = Container.from_json(DATA / 'h_box.json').sample(7000, rng)
    _, counts = np.unique(np.floor(points), axis=0, return_counts=True)
    assert len(counts) == 7
    assert np.abs(counts - 1000).max() < 5 * sqrt(1000)


def test_no_samples(rng):
    assert Container.from_json(DATA / 'cube.json').sample(0, rng).shape == (0, 3)


# Validation


@pytest.mark.parametrize('name', ['cube', 'h_box', 'ribbed_cage', 'stoyan_yaskov_5'])
@pytest.mark.filterwarnings('ignore:invalid value encountered in divide')
class TestBrokenContainers:
    def test_missing_face(self, name):
        with pytest.raises(ValueError, match='do not match along'):
            build(faces_of(name)[1:])

    def test_repeated_face(self, name):
        faces = faces_of(name)
        with pytest.raises(ValueError, match='do not match along'):
            build([*faces, faces[0]])

    def test_one_face_reversed(self, name):
        faces = faces_of(name)
        faces[2]['vertices'].reverse()
        for hole in faces[2].get('holes', []):
            hole.reverse()
        with pytest.raises(ValueError, match='do not match along'):
            build(faces)

    def test_every_face_reversed(self, name):
        faces = faces_of(name)
        for face in faces:
            # Reversed, but still starting with the same three vertices.
            face['vertices'] = face['vertices'][2::-1] + face['vertices'][:2:-1]
            for hole in face.get('holes', []):
                hole.reverse()
        with pytest.raises(ValueError, match='normals point out'):
            build(faces)

    def test_moved_vertex(self, name):
        faces = faces_of(name)
        faces[0]['vertices'][-1] = [x + 1e-6 for x in faces[0]['vertices'][-1]]
        with pytest.raises(ValueError, match='do not match along'):
            build(faces)

    def test_vertex_in_the_middle_of_an_edge(self, name):
        faces = faces_of(name)
        a, b = faces[1]['vertices'][:2]
        faces[1]['vertices'].insert(1, [(x + y) / 2 for x, y in zip(a, b, strict=True)])
        with pytest.raises(ValueError, match='on a line with its neighbors'):
            build(faces)


@pytest.mark.filterwarnings('ignore:invalid value encountered in divide')
def test_the_error_lists_every_problem():
    faces = faces_of('cube')
    a, b = faces[1]['vertices'][:2]
    faces[1]['vertices'].insert(1, [(x + y) / 2 for x, y in zip(a, b, strict=True)])
    with pytest.raises(ValueError, match='not valid') as error:
        build(faces[:-1])
    lines = str(error.value).splitlines()[1:]
    assert sum('on a line' in line for line in lines) == 1
    # The missing face has 4 edges, and one of them was cut in two above.
    assert sum('do not match' in line for line in lines) == 5


@pytest.mark.parametrize(
    ('ring', 'holes', 'problem'),
    [
        ([(0, 0), (4, 0), (0, 4), (4, 4)], [], 'cross'),
        (
            [(4, 4), (2, 1), (0, 4), (0, 0), (4, 0)],
            [],
            'first three vertices turn the opposite way',
        ),
        (SQUARE, [[(1, 1), (2, 1), (2, 2), (1, 2)]], 'runs the same way'),
        (SQUARE, [[(3, 3), (3, 5), (5, 5), (5, 3)]], 'cross'),
        (SQUARE, [[(0, 2), (1, 3), (1, 1)]], 'is on the edge'),
        (SQUARE, [[(1, 1), (2, 2)]], 'fewer than 3 vertices'),
    ],
)
def test_broken_faces(ring, holes, problem):
    assert any(problem in found for found in flat_face(ring, *holes)._problems())


def test_vertex_off_the_plane():
    face = flat_face(SQUARE)
    face.vertices[3] = (0.0, 4.0, 1e-3)
    assert any('off the plane' in problem for problem in face._problems())


def test_a_face_may_touch_itself_at_a_vertex():
    # As in stoyan_yaskov_5, where an obstacle meets a wall at one corner.
    assert flat_face([(0, 4), (0, 0), (2, 2), (4, 0), (4, 4), (2, 2)])._problems() == []


def test_one_edge_may_run_along_several():
    # The cube with one side cut in two, so that its neighbors' edges are longer than its own.
    container = Container.from_json(DATA / 'cube.json')
    faces = [{'vertices': [list(v) for v in face.vertices]} for face in container.faces]
    a, b, c, d = (np.array(v) for v in faces.pop()['vertices'])
    ab, cd = (a + b) / 2, (c + d) / 2
    for half in ((a, ab, cd, d), (ab, b, c, cd)):
        faces.append({'vertices': [v.tolist() for v in half]})
    assert build(faces).volume == pytest.approx(1)


def test_layers_alternate_between_entering_and_leaving():
    face = flat_face([(0, 0), (6, 0), (6, 4), (4, 1), (3, 4), (2, 1), (0, 4)])
    _, _, layers = face._layers
    for height in (0.5, 2, 3.5):
        crossed = [
            x_low + slope * (height - y_low)
            for layer in layers
            for y_low, y_high, x_low, slope in layer
            if y_low <= height < y_high
        ]
        assert all(left < right for left, right in pairwise(crossed))
        assert len(crossed) % 2 == 0


def test_layers_of_a_face_whose_edges_cross():
    # Some edges of this ring hide each other in a cycle, so there is no order to put them in.
    face = flat_face([(3, 0), (0, 2), (3, 1), (1, 0), (5, 3)])
    with pytest.raises(ValueError, match='cross each other'):
        _ = face._layers


def test_many_points_at_once(container, rng):
    vertices = np.concatenate([face.edges[0] for face in container.faces])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    points, faces = [], []
    for f, face in enumerate(container.faces):
        starts, ends = face.edges
        # Points on the face's plane, inside and outside the face, its vertices and the middles of its edges.
        new = [*points_on_plane(face, low, high, 10, rng), *starts, *(starts + ends) / 2]
        points += new
        faces += [f] * len(new)
    points, faces = np.array(points), np.array(faces)

    one_by_one = [container.faces[f].contains(x) for x, f in zip(points, faces, strict=True)]
    np.testing.assert_array_equal(container.faces_contain(points, faces), one_by_one)
    np.testing.assert_array_equal(
        container.contains(points), [container.contains(x) for x in points]
    )
    face = container.faces[0]
    np.testing.assert_array_equal(face.contains(points), [face.contains(x) for x in points])
    np.testing.assert_array_equal(face.on_edge(points), [face.on_edge(x) for x in points])
