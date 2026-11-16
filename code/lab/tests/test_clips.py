"""lab.clips: moving shapes with their ground truth."""
import numpy as np
from lab import clips


def test_clip_shapes_values_and_determinism():
    c = clips.make_clip(5, frames=12, size=32, objects=2)
    assert c.video.shape == (12, 3, 32, 32) and c.video.dtype == np.float32
    assert c.tracks.shape == (2, 12, 2) and c.masks.shape == (2, 12, 32, 32)
    assert 0 <= c.video.min() and c.video.max() <= 1
    np.testing.assert_array_equal(c.video, clips.make_clip(5, frames=12, size=32, objects=2).video)


def test_tracks_are_mask_centres_and_stay_inside():
    for seed in range(20):
        c = clips.make_clip(seed, frames=16)
        rows, cols = np.nonzero(c.masks[0, 0])
        assert abs(cols.mean() + 0.5 - c.tracks[0, 0, 0]) < 1.0
        assert c.masks[0].sum(axis=(1, 2)).min() > 10
        assert c.tracks.min() >= 2 and c.tracks.max() <= 30


def test_motion_follows_the_caption():
    c = clips.make_clip(1, frames=4, speed=(1.0, 1.0))
    shape, colour, direction = c.shapes[0]
    assert c.caption.startswith(f"a {colour} {shape} moves {direction}")
    step = c.tracks[0, 1] - c.tracks[0, 0]
    ux, uy = clips.DIRECTIONS[direction]
    if not c.bounced[0]:
        assert np.sign(step[0]) == ux and np.sign(step[1]) == uy
    assert abs(np.hypot(*step) - 1.0) < 1e-5 or c.bounced[0]


def test_occluder_hides_objects_and_masks_still_see_them():
    c = clips.make_clip(2, occluder=True)
    bar = np.all(np.isclose(c.video[0], 0.5), axis=0)
    assert bar.sum() == 6 * 32
    hidden = c.masks[0] & bar[None]
    assert np.allclose(c.video[:, 0][hidden], 0.5)


def test_batch_and_captions():
    video, captions, tracks = clips.make_clips(8, 0, objects=2)
    assert tuple(video.shape) == (8, 16, 3, 32, 32) and tuple(tracks.shape) == (8, 2, 16, 2)
    assert all(t.count(" moves ") == 2 for t in captions)
    assert clips.caption([("disc", "red", "left")]) == "a red disc moves left"


def test_overrides_and_no_false_bounce():
    c = clips.make_clip(0, shapes=("square",), speed=(1.5, 1.5), radius=(4.0, 4.0),
                        directions=("right",), starts=((5.0, 16.0),))
    assert c.caption.endswith("square moves right") and not c.bounced[0]
    np.testing.assert_allclose(c.tracks[0, :, 0], 5.0 + 1.5 * np.arange(16))
    assert np.all(c.tracks[0, :, 1] == 16.0)
    d = clips.make_clip(0, shapes=("square",), speed=(1.5, 1.5), radius=(4.0, 4.0))
    assert d.shapes[0][:2] == c.shapes[0][:2]
