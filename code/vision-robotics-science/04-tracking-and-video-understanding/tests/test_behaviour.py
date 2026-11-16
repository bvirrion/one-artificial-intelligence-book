"""Detections, the three linkers, the consolidated tracker, the CLEAR MOT counts and the action
clips, each against the broken version it must reject."""
import sys
from pathlib import Path

import numpy as np
from lab.detscenes import make_clip

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(STEPS))

import actions  # noqa: E402
import tracks  # noqa: E402


def load(name, edits=(), cut="\nclip = make_clip", names=None):
    text = (STEPS / name).read_text(encoding="utf8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    if cut and cut in text:
        text = text[:text.index(cut)]
    elif "\ndets = detections(" in text:
        text = text[:text.index("\ndets = detections(")]
    names = dict(names or {})
    exec(text, names)
    return names


def owners(dets, tracked, frame):
    return [dict((int(dets[frame][1][j]), t) for t, j in tracked[frame].items())[k] for k in range(3)]


def test_detections_drop_hidden_and_missed_balls():
    clip = make_clip(30)
    all_seen = tracks.detections(clip, miss=0.0, visible=0.0)
    assert all(len(b) == 3 for b, _ in all_seen)
    half = tracks.detections(clip, miss=0.0, visible=0.5)
    assert sum(len(b) for b, _ in half) == int((clip.visible >= 0.5).sum())
    missed = tracks.detections(clip, miss=0.5, visible=0.0, seed=1)
    assert 0.3 < 1 - sum(len(b) for b, _ in missed) / 180 < 0.7
    b, ids = all_seen[10]
    assert np.abs(b - clip.boxes[10, ids]).max() < 3      # noise of 0.5 pixel


def test_nearest_and_iou_swap_at_the_crossing_and_velocity_does_not():
    dets = tracks.detections(make_clip(30), miss=0.0, visible=0.0)
    for name in ("s03_nearest.py", "s04_hungarian.py"):
        out = load(name)["link"](dets)
        assert owners(dets, out, 21) == [1, 2, 0] and owners(dets, out, 59) == [1, 0, 2]
    out = load("s05_velocity.py")["link"](dets)
    assert owners(dets, out, 59) == [1, 2, 0]
    still = load("s05_velocity.py", edits=[("np.array(tracks) + np.array(speed)", "np.array(tracks)")])
    assert owners(dets, still["link"](dets), 59) == [1, 0, 2]   # without the motion: swapped


def test_consolidated_tracker_matches_the_steps():
    clip = make_clip(30)
    for miss in (0.0, 0.1):
        dets = tracks.detections(clip, miss=miss, visible=0.0)
        for max_age in (0, 5):
            step = load("s06_misses.py")["link"](dets, max_age)
            assert step == tracks.track(dets, cost="iou", motion=True, max_age=max_age)


def test_identity_switches_and_mota_by_hand():
    dets = [(np.zeros((2, 4)), np.array([0, 1]))] * 4
    tracked = [{0: 0, 1: 1}, {0: 1, 1: 0}, {0: 1}, {2: 0, 0: 1}]   # swap, miss, new track
    s = tracks.scores(dets, tracked, [2] * 4)
    assert s["misses"] == 1 and s["switches"] == 3
    assert np.isclose(s["MOTA"], 1 - 4 / 8)


def test_action_clips_plant_the_shortcut_and_shuffling_breaks_order():
    x, y, dark = actions.make_actions(200, seed=5, shortcut=0.9)
    assert 0.85 < ((y == 0) == dark).mean() < 0.95 and 0.35 < y.mean() < 0.65
    centre = [np.argwhere(c[0] - c[1] > 0.3)[:, 1].mean() for c in x[0]]   # red pixels
    assert (np.diff(centre) > 0).all() == bool(y[0]) and (np.diff(centre) < 0).all() == (not y[0])
    _, _, flipped = actions.make_actions(200, seed=5, shortcut=0.1)
    assert ((y == 0) == flipped).mean() < 0.15
