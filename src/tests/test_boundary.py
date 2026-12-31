"""
Tests for tsgo.boundary, on the 13 containers in data/containers with the three norms. The distance is compared with
points sampled on the boundary, and the gradient with finite differences.
"""

from pathlib import Path

import numpy as np
import pytest

from tsgo.boundary import signed_distance
from tsgo.container import Container
from tsgo.norms import Euclidean, SupNorm, Taxicab

DATA = Path(__file__).parents[2] / 'data' / 'containers'
NAMES = sorted(path.stem for path in DATA.glob('*.json'))


@pytest.fixture(scope='module', params=NAMES)
def container(request) -> Container:
    return Container.from_json(DATA / f'{request.param}.json')


@pytest.fixture(params=[Euclidean, Taxicab, SupNorm], ids=lambda kind: kind.__name__)
def norm(request):
    return request.param()


def around(container: Container, n: int, seed: int) -> np.ndarray:
    # Random points in a box a bit larger than the container, so that some are inside and some outside.
    vertices = np.concatenate([face.edges[0] for face in container.faces])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    margin = 0.2 * (high - low).max()
    return np.random.default_rng(seed).uniform(low - margin, high + margin, size=(n, 3))


def on_boundary(container: Container, n: int) -> np.ndarray:
    # Points on the edges, and points of each face's plane that are on the face.
    rng = np.random.default_rng(1)
    samples = []
    for face in container.faces:
        starts, ends = face.edges
        samples.append(starts + rng.uniform(size=(20, len(starts), 1)) * (ends - starts))
        low, high = starts.min(axis=0), starts.max(axis=0)
        points = rng.uniform(low, high, size=(n, 3))
        points -= ((points - starts[0]) @ face.normal)[:, None] * face.normal
        samples.append(points[[face.contains(point) for point in points]])
    return np.concatenate([sample.reshape(-1, 3) for sample in samples])


def test_nearest_point(container: Container, norm) -> None:
    points = around(container, 200, seed=0)
    s, nearest, _ = signed_distance(points, container, norm)

    np.testing.assert_array_equal(s > 0, [container.contains(point) for point in points])
    np.testing.assert_allclose(norm(points - nearest), np.abs(s), atol=1e-9)
    for y in nearest:
        assert any(face.on_edge(y) or face.contains(y) for face in container.faces)
    sampled = norm(points[:, None] - on_boundary(container, 100)).min(axis=1)
    assert (np.abs(s) <= sampled + 1e-9).all()


def test_gradient(container: Container, norm) -> None:
    points = around(container, 300, seed=2)
    s, _, gradients = signed_distance(points, container, norm)
    step = 1e-7

    slopes = np.empty_like(gradients)
    smooth = np.ones(len(points), dtype=bool)
    for k, direction in enumerate(np.eye(3)):
        after = signed_distance(points + step * direction, container, norm)[0]
        before = signed_distance(points - step * direction, container, norm)[0]
        slopes[:, k] = (after - before) / (2 * step)
        # At a kink the slopes on the two sides differ, and there is no gradient to compare with.
        smooth &= np.abs(after - 2 * s + before) / step < 1e-5

    assert smooth.mean() > 0.95
    np.testing.assert_allclose(gradients[smooth], slopes[smooth], atol=1e-5)


def test_points_on_the_boundary(container: Container, norm) -> None:
    face = container.faces[0]
    # The middle of an edge of the first face, and its first vertex.
    points = np.array([(face.edges[0][0] + face.edges[1][0]) / 2, face.edges[0][0]])
    s, nearest, gradients = signed_distance(points, container, norm)

    np.testing.assert_allclose(s, 0, atol=1e-9)
    np.testing.assert_allclose(nearest, points, atol=1e-9)
    assert np.isfinite(gradients).all()


@pytest.mark.parametrize('nearest_axis', [0, 1, 2])
def test_gradient_where_walls_are_nearly_tied(norm, nearest_axis: int) -> None:
    # Near a corner of the cube, with one wall closer than the other two by 1e-9, which is within the tolerance for
    # being on a face. The gradient must still be that of the closest wall.
    cube = Container.from_json(DATA / 'cube.json')
    point = np.full((1, 3), 0.2)
    point[0, nearest_axis] += 1e-9

    s, _, gradients = signed_distance(point, cube, norm)

    assert s[0] == pytest.approx(0.3 - 1e-9, abs=1e-12)
    np.testing.assert_allclose(gradients[0], -np.eye(3)[nearest_axis], atol=1e-12)


def test_nearest_point_just_inside_an_edge() -> None:
    # A point near the apex of the pointy star, whose nearest point on the closest face is 5e-9 from an edge of it.
    # Taken as off the face, the distance comes out 6e-9 too large under l1.
    star = Container.from_json(DATA / 'pointy_star.json')
    norm = Taxicab()
    point = np.array([[-1.75544803e-09, 1.69347305e-10, 6.0]])
    normals = np.array([face.normal for face in star.faces])
    vertices = np.array([face.vertices[0] for face in star.faces], dtype=float)
    planes = norm.plane_distance(point, normals, vertices)[1][0]

    s = signed_distance(point, star, norm)[0][0]

    # The closest faces are the four of the upper spike, each at about 1.
    assert s == pytest.approx(planes[planes > 0.5].min(), abs=1e-12)
