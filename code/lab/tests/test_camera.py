"""lab.camera: the pinhole, its pose, distortion, rays and the ray caster (Book 14, chapter 1)."""
import numpy as np
import pytest
from lab.camera import Camera, Scene, distort, intrinsics, look_at, render, ring, undistort


def camera(dist=(0.0, 0.0), size=(64, 48)):
    return Camera(intrinsics(50.0, size), *look_at((1.0, -3.0, 1.5), (0.0, 0.0, 0.3)), size, dist)


def test_look_at_is_a_rotation_with_up_at_the_top():
    cam = camera()
    assert np.allclose(cam.R @ cam.R.T, np.eye(3)) and np.linalg.det(cam.R) == pytest.approx(1.0)
    uv, depth, seen = cam.project(np.array([[0.0, 0.0, 0.3], [0.0, 0.0, 1.3]]))
    assert uv[0] == pytest.approx([32.0, 24.0]) and seen.all()
    assert uv[1, 1] < uv[0, 1]  # a point above the target is higher in the image: smaller v
    assert depth[0] == pytest.approx(np.linalg.norm([1.0, -3.0, 1.2]))


def test_points_behind_the_camera_are_not_seen():
    cam = camera()
    behind = -cam.R.T @ cam.t - cam.R[2]  # one metre behind the eye
    _, depth, seen = cam.project(behind[None])
    assert depth[0] == pytest.approx(-1.0) and not seen[0]


def test_projection_matches_the_matrix_form():
    cam, pts = camera(), np.random.default_rng(0).uniform(-0.5, 0.5, (20, 3))
    h = np.hstack([pts, np.ones((20, 1))]) @ (cam.K @ np.hstack([cam.R, cam.t[:, None]])).T
    assert np.allclose(cam.project(pts)[0], h[:, :2] / h[:, 2:])


@pytest.mark.parametrize("k", [(-0.2, 0.05), (0.1, 0.0), (-0.05, -0.01)])
def test_undistort_inverts_distort(k):
    xy = np.random.default_rng(1).uniform(-0.6, 0.6, (50, 2))
    assert np.abs(undistort(distort(xy, k), k) - xy).max() < 1e-12
    assert np.abs(distort(xy, k) - xy).max() > 1e-3  # the distortion is not the identity


@pytest.mark.parametrize("dist", [(0.0, 0.0), (-0.2, 0.05)])
def test_each_ray_projects_back_to_its_pixel_centre(dist):
    cam = camera(dist)
    origins, dirs = cam.rays()
    uv, _, seen = cam.project(origins + 2.0 * dirs)
    u, v = np.meshgrid(np.arange(64) + 0.5, np.arange(48) + 0.5)
    assert seen.all() and np.abs(uv - np.stack([u.ravel(), v.ravel()], 1)).max() < 1e-9
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)


def test_render_depth_of_a_sphere_on_the_axis():
    cam = Camera(intrinsics(40.0, (33, 33)), *look_at((0.0, -5.0, 1.0), (0.0, 0.0, 1.0)), (33, 33))
    image, depth = render(Scene(spheres=[((0.0, 0.0, 1.0), 1.0, (1.0, 0.0, 0.0), 0.0)]), cam)
    assert image.shape == (3, 33, 33) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert depth[16, 16] == pytest.approx(4.0)  # the centre pixel's ray is the optical axis
    assert np.isinf(depth[0, 16])  # above the sphere: sky
    assert image[0, 16, 16] > image[2, 16, 16]  # the sphere is red


def test_supersampling_averages_and_keeps_the_size():
    cam = camera(size=(16, 12))
    scene = Scene(boxes=[((-0.3, -0.3, 0.0), (0.3, 0.3, 0.6), (0.2, 0.8, 0.2))])
    one, depth1 = render(scene, cam)
    four, depth4 = render(scene, cam, supersample=4)
    assert four.shape == one.shape and np.array_equal(depth1, depth4)
    assert 0 < np.abs(four - one).mean() < 0.1


def test_ring_cameras_all_look_at_the_target():
    for cam in ring(6, 2.0, 1.0, (0.0, 0.0, 0.5), 40.0, (32, 32)):
        assert cam.project(np.array([[0.0, 0.0, 0.5]]))[0][0] == pytest.approx([16.0, 16.0])
