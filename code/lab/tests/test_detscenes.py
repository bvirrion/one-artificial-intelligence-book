"""Generated detection scenes and clips: their truth agrees with their pixels, and a seed draws the same scene."""
import numpy as np
from lab.detscenes import SHAPES, box_of, coverage, make_clip, make_scene, make_scenes


def test_a_seed_draws_the_same_scene():
    a, b = make_scene(7), make_scene(7)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.boxes, b.boxes)
    assert not np.array_equal(make_scene(8).image, a.image)
    many = make_scenes(5, seed=3)
    assert np.array_equal(many[2].image, make_scene(3 * 1_000_003 + 2).image)


def test_truth_matches_the_pixels():
    for s in make_scenes(40, seed=0):
        assert s.image.shape == (3, 64, 64) and s.image.dtype == np.float32
        assert 0 <= s.image.min() and s.image.max() <= 1
        assert len(s.boxes) == len(s.labels) == len(s.masks) == len(s.meta) >= 1
        for box, mask, lab, meta in zip(s.boxes, s.masks, s.labels, s.meta, strict=True):
            assert np.array_equal(box, box_of(mask))
            assert SHAPES[lab] == meta["shape"] and 0 <= meta["occluded"] < 1
            assert np.all(box[:2] < box[2:]) and box.min() >= 0 and box.max() <= 64
        assert not np.any(s.masks.sum(0) > 1)            # visible masks do not overlap
        assert set(np.unique(s.depth)) <= {10.0, 9.0, 8.0, 7.0, 6.0}


def test_coverage_areas():
    assert abs(coverage("circle", 32, 32, 10, 64).sum() - np.pi * 100) < 3
    assert abs(coverage("square", 32, 32, 10, 64).sum() - (17.0) ** 2) < 1e-6
    assert abs(coverage("cross", 32, 32, 9, 64).sum() - (2 * 18 * 6 - 36)) < 1e-6


def test_clip_balls_stay_inside_and_bounce():
    c = make_clip(4, frames=80, motion="turns")
    assert c.frames.shape == (80, 3, 64, 64) and c.boxes.shape == (80, 3, 4)
    assert c.centres.min() >= 4 - 1e-4 and c.centres.max() <= 60 + 1e-4
    step = np.diff(c.centres, axis=0)
    assert np.linalg.norm(step, axis=2).max() <= 1.6 + 1e-4   # a bounce never lengthens a step
    assert np.all((c.visible >= 0) & (c.visible <= 1))
    flips = np.sign(step[1:]) != np.sign(step[:-1])
    assert flips.any()
