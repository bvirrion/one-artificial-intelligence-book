"""The pinhole, the matrices, the pose, distortion, sampling, noise and calibration, each with the broken
version it must reject."""
import math
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=(), cut=None):
    text = (STEPS / step).read_text(encoding="utf8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {}
    exec(text if cut is None else text[:text.index(cut)], names)
    return names


def widths(pinhole, cube, d):
    image = pinhole(cube + [0.0, 0.0, d])
    return np.ptp(image[0::2, 0]), np.ptp(image[1::2, 0])


def test_the_pinhole_shrinks_with_distance_and_the_bug_does_not():
    good = load("s01_corners.py", cut="\nfor distance")
    bad = load("s02_no_divide.py", cut="\nfor distance")
    near1, far1 = widths(good["pinhole"], good["CUBE"], 1.0)
    near4, _ = widths(good["pinhole"], good["CUBE"], 4.0)
    assert near1 == pytest.approx(0.5) and far1 == pytest.approx(1 / 3) and near4 == pytest.approx(0.125)
    b1, bf1 = widths(bad["pinhole"], bad["CUBE"], 1.0)
    b4, _ = widths(bad["pinhole"], bad["CUBE"], 4.0)
    assert b1 == b4 == bf1  # the property the good camera has and the bug lacks


def test_homogeneous_projection_and_its_scale():
    s = load("s04_intrinsics.py", cut="\nfor distance")
    pts = np.random.default_rng(0).uniform([-1, -1, 0.5], [1, 1, 5], (30, 3))
    assert np.allclose(s["project"](s["P"], pts), 56 * pts[:, :2] / pts[:, 2:] + 32)
    h = s["homogeneous"](pts[:1]) @ s["P"].T
    for scale in (3.0, -0.5):
        assert np.allclose((scale * h)[0, :2] / (scale * h)[0, 2], h[0, :2] / h[0, 2])


def test_the_lamp_behind_lands_inside_the_image_unless_depth_is_checked():
    s = load("s05_pose.py")
    naive = s["naive"]
    u, v = naive[0] / naive[2], naive[1] / naive[2]
    assert 0 <= u < 64 and 0 <= v < 64  # a bounds check alone would keep it
    assert s["cam"][2] < 0 and not s["camera"].project(s["lamp"][None])[2][0]
    assert s["cam"][1] < 0 and v > 32  # above the camera, drawn below the centre: mirrored


def test_dolly_keeps_the_front_face_and_grows_the_wall():
    s = load("s06_dolly.py", cut="\nprint(")
    from lab.camera import Camera, intrinsics, look_at
    walls = []
    for d in (1.0, 3.0, 8.0):
        f = 56.0 * (d - 0.25)
        cam = Camera(intrinsics(f, (64, 64)), *look_at((0.0, -d, 0.25), (0.0, 0.0, 0.25)), (64, 64))
        assert s["width"](cam, s["CUBE"][[0, 4]]) == pytest.approx(28.0)
        walls.append(s["width"](cam, s["WALL"]))
        assert walls[-1] == pytest.approx(112 * (d - 0.25) / (d + 3))
    assert walls == sorted(walls)


def test_back_projection_round_trip_and_constant_cube_share():
    out = (STEPS.parent / "outputs/s07_render.txt").read_text(encoding="utf8").splitlines()[2:]
    assert [line.split()[2] for line in out] == ["19.1%"] * 3
    assert all(float(line.split()[-1]) < 1e-12 for line in out)


def test_first_order_undistortion_is_worse_than_newton():
    from lab.camera import distort, undistort
    k = (-0.2, 0.05)
    xy = np.array([[0.5, 0.5]])
    xd = distort(xy, k)
    rd = np.linalg.norm(xd)
    first = rd * (1 - k[0] * rd**2 - k[1] * rd**4)
    assert abs(first - math.sqrt(0.5)) * 56 > 0.5
    assert np.abs(undistort(xd, k) - xy).max() * 56 < 1e-9


def test_aliasing_frequencies_and_the_box_filter():
    s = load("s09_sampling.py", cut="\nprint(")
    for cycles, alias in ((3, 3), (6, 6), (12, 4), (28, 4)):
        assert s["strongest"](s["capture"](cycles, 1))[0] == alias
    for cycles in (12, 28):
        x = math.pi * cycles / 16
        _, amp = s["strongest"](s["capture"](cycles, 64))
        assert amp == pytest.approx(0.5 * abs(math.sin(x) / x), abs=0.005)


def test_snr_follows_shot_plus_read_noise():
    rng = np.random.default_rng(1)
    for n in (4, 400):
        counts = rng.poisson(n, 100_000) + rng.normal(0, 3.0, 100_000)
        assert counts.mean() / counts.std() == pytest.approx(n / math.sqrt(n + 9), rel=0.03)


def calibration(edits=()):
    return load("s11_calibrate.py", edits, cut="\nviews = make_views")


def test_closed_form_is_exact_without_noise_and_wrong_with_a_broken_constraint():
    s = calibration([("NOISE = 0.3", "NOISE = 0.0")])
    views = s["make_views"](5)
    K = s["closed_form"]([s["homography"](s["BOARD"][:, :2], uv) for uv in views])
    assert np.allclose(K, s["K_TRUE"], atol=1e-6)
    m = calibration([("NOISE = 0.3", "NOISE = 0.0"),
                     ("constraint(H, 0, 0) - constraint(H, 1, 1)]", "constraint(H, 0, 0) + constraint(H, 1, 1)]")])
    with np.errstate(invalid="ignore"):
        Km = m["closed_form"]([m["homography"](m["BOARD"][:, :2], uv) for uv in m["make_views"](5)])
    assert not np.allclose(Km, m["K_TRUE"], atol=1.0)


def test_refinement_reaches_the_noise_floor():
    s = calibration()
    views = s["make_views"](8)
    Hs = [s["homography"](s["BOARD"][:, :2], uv) for uv in views]
    K0 = s["closed_form"](Hs)
    start = np.concatenate([K0[[0, 1, 0, 1], [0, 1, 2, 2]], *[np.concatenate(s["pose"](K0, H)) for H in Hs]])
    final = s["gauss_newton"](start, views)
    assert s["rms"](final, views) < s["rms"](start, views) < 0.3 * math.sqrt(2) * 1.05
    assert abs(final[0] - 500) < 10 and abs(final[1] - 505) < 10


def test_the_unit_changes_translations_not_intrinsics_or_error():
    out = (STEPS.parent / "outputs/s13_units.txt").read_text(encoding="utf8").splitlines()[1:]
    m, c = (line.split(":", 1)[1] for line in out)
    assert m.split(", error")[0] == c.split(", error")[0]
    assert m.split("error ")[1][:5] == c.split("error ")[1][:5]
    tm = [float(x) for x in m.split("[")[1].rstrip("]").split()]
    tc = [float(x) for x in c.split("[")[1].rstrip("]").split()]
    assert np.allclose(np.array(tc), 100 * np.array(tm), rtol=0.01)


def test_damping_converges_where_gauss_newton_does_not():
    out = (STEPS.parent / "outputs/s12_damping.txt").read_text(encoding="utf8").splitlines()
    gn = [line for line in out if "Gauss-Newton" in line]
    damped = [line for line in out if line.startswith("  damped")]
    assert all(float(line.split("fx")[1].split(",")[0]) < 0 for line in gn)
    errors = [float(line.split()[-1]) for line in damped]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.45
