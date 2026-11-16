"""The chapter's geometry against known answers: the constraint, the eight-point algorithm with
and without normalisation, the four poses, triangulation, the chain and the scale."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import geometry as g  # noqa: E402


def test_epipolar_constraint_holds_for_exact_matches():
    v = g.two_views(noise=0.0)
    F = np.linalg.inv(g.K).T @ g.essential(*g.relative(*v.cams)) @ np.linalg.inv(g.K)
    assert g.epipolar_error(F, v.uv1, v.uv2).max() < 1e-9


def test_eight_point_recovers_E_up_to_scale_and_rank_two():
    v = g.two_views(noise=0.0)
    E = g.eight_point(g.normalised(v.uv1), g.normalised(v.uv2))
    true = g.essential(*g.relative(*v.cams))
    true /= np.linalg.norm(true)
    assert min(np.linalg.norm(E - true), np.linalg.norm(E + true)) < 1e-9
    assert np.linalg.matrix_rank(E, tol=1e-9) == 2


def test_normalisation_beats_raw_pixels_on_noise():
    v = g.two_views()
    raw = g.epipolar_error(g.eight_point(v.uv1, v.uv2, normalise=False), v.uv1, v.uv2).mean()
    good = g.epipolar_error(g.eight_point(v.uv1, v.uv2), v.uv1, v.uv2).mean()
    assert good < 1.0 < 3 * good < raw


def test_normaliser_centres_and_scales():
    uv = np.random.default_rng(0).uniform(0, 640, (30, 2))
    x = (g.homogeneous(uv) @ g.normaliser(uv).T)[:, :2]
    assert np.allclose(x.mean(0), 0) and np.isclose(np.linalg.norm(x, axis=1).mean(), np.sqrt(2))


def test_only_one_pose_passes_cheirality():
    v = g.two_views(noise=0.0)
    n1, n2 = g.normalised(v.uv1), g.normalised(v.uv2)
    R_true, t_true = g.relative(*v.cams)
    R, t, X = g.two_view_pose(n1, n2)
    assert np.allclose(R, R_true, atol=1e-8) and np.allclose(t, t_true / np.linalg.norm(t_true), atol=1e-8)
    assert (X[:, 2] > 0).all()
    fronts = []
    for R_, t_ in g.poses(g.eight_point(n1, n2)):
        Y = g.triangulate(np.c_[np.eye(3), np.zeros(3)], np.c_[R_, t_], n1, n2)
        fronts.append(((Y[:, 2] > 0) & ((Y @ R_.T + t_)[:, 2] > 0)).mean())
    assert sorted(fronts) == [0, 0, 0, 1]


def test_triangulation_is_exact_with_true_cameras():
    v = g.two_views(noise=0.0)
    X = g.triangulate(*(g.projection(c) for c in v.cams), v.uv1, v.uv2)
    assert np.abs(X - v.points).max() < 1e-9


def test_scaled_scene_gives_the_same_pixels():
    a, b = g.two_views(), g.two_views(scale=2.0)
    assert np.array_equal(a.uv1, b.uv1) and np.array_equal(a.uv2, b.uv2)


def test_chain_is_exact_without_noise():
    _, cams, uvs = g.views(steps=(0.0, 0.5, 1.0), noise=0.0)
    est, _ = g.chain(uvs, first_step=0.5)
    for (R, t), (R_, t_) in zip(est, g.in_first_frame(cams), strict=True):
        assert np.allclose(R, R_, atol=1e-8) and np.allclose(t, t_, atol=1e-7)


def test_plane_makes_the_equations_degenerate():
    v = g.two_views(noise=0.0, plane=True)
    a, b = ((g.homogeneous(uv) @ g.normaliser(uv).T)[:, :2] for uv in (v.uv1, v.uv2))
    s = np.linalg.svd(g.design(a, b), compute_uv=False)
    assert s[-3] / s[0] < 1e-9 and s[-4] / s[0] > 1e-3


@pytest.mark.parametrize("seed", [0, 1])
def test_angle_of_a_known_rotation(seed):
    from scipy.spatial.transform import Rotation
    R = Rotation.from_euler("z", 30 + seed, degrees=True).as_matrix()
    assert np.isclose(g.angle(np.eye(3), R), 30 + seed)
