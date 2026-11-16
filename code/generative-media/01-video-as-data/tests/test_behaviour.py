"""What the chapter claims, run from its steps on small cases with known answers."""
import contextlib
import importlib.util
import io
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_clip_shape_and_shuffle_keeps_frames_but_not_motion():
    m = load("s03_shuffle")
    assert m.video.shape == (32, 3, 32, 32)
    assert m.per_frame(m.video) == m.per_frame(m.shuffled)
    assert m.changed(m.shuffled).mean() > 5 * m.changed(m.video).mean()


def test_entropy_of_known_distributions():
    m = load("s04_entropy")
    assert m.entropy(np.zeros(100)) == 0.0
    assert m.entropy(np.arange(8)) == 3.0
    assert abs(m.entropy(np.array([0, 0, 0, 1])) - 0.8113) < 1e-4


def test_block_matching_recovers_a_known_shift_with_the_sign_convention():
    m = load("s06_compensate")
    rng = np.random.default_rng(0)
    prev = rng.random((3, 32, 32)).astype(np.float32)
    cur = np.roll(prev, shift=(1, 2), axis=(1, 2))  # content moves right by 2 and down by 1
    field = m.block_match(prev, cur)
    inner = field[1:-1, 1:-1].reshape(-1, 2)
    assert np.all(inner == (2, 1))  # (dx, dy)
    pred = m.compensate(prev, field)
    assert np.allclose(pred[:, 4:-4, 4:-4], cur[:, 4:-4, 4:-4])


def test_ties_prefer_the_zero_vector():
    m = load("s05_block_match")
    flat = np.zeros((3, 16, 16), dtype=np.float32)
    assert np.all(m.block_match(flat, flat) == 0)


def test_codec_is_lossless_and_drift_grows():
    g = load("s07_gop")
    assert np.array_equal(g.decode(g.encode(g.q)), g.q)
    assert g.size(("I", g.q[0])) == 3072
    d = load("s08_drift")
    assert max(d.closed) < 2 and d.open_loop[-1] > 10 * max(d.closed[-5:])


def test_lucas_kanade_on_a_smooth_blob_and_the_aperture():
    m = load("s10_aperture")
    row, col = np.mgrid[0:32, 0:32].astype(np.float64)
    blob = lambda x, y: np.exp(-((col - x) ** 2 + (row - y) ** 2) / 18)  # noqa: E731
    flow, eig = m.lucas_kanade(blob(15, 15), blob(15.3, 15.2))
    good = eig[..., 0] > 0.2 * eig[..., 0].max()
    assert np.allclose(flow[good].mean(axis=0), (0.3, 0.2), atol=0.02)
    edge = lambda x: 1 / (1 + np.exp(-(col - x)))  # noqa: E731  a vertical edge
    flow, _ = m.lucas_kanade(edge(15), edge(15.3))
    assert np.allclose(flow[8:24, 10:20, 1], 0, atol=1e-9)  # nothing along the edge
    assert abs(flow[16, 15, 0] - 0.3) < 0.03


def test_wagon_wheel_and_budget():
    w = load("s11_wagon_wheel")
    assert [w.apparent_step(w.cross(s)) for s in (18, 54, 90)] == [18, -36, 0]
    b = load("s13_budget")
    assert b.tokens(32, 32, 32, 4, 8) == b.BASE.block_size == 128
    assert b.tokens(240, 256, 256, 1, 16) == 61440
