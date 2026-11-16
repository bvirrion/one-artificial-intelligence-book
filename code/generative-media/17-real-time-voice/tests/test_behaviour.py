"""What the chapter's code does, on synthetic signals and no cached model: voice activity,
the endpoint, the barge-in detector, the room, the echo canceller, chunked vocoding joins."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import rt  # noqa: E402
from s09_echo import cancel  # noqa: E402


def tone(seconds, level=0.1):
    t = np.arange(int(seconds * 16000)) / 16000
    return level * np.sin(2 * np.pi * 200 * t)


def test_activity_and_endpoint():
    wave = np.concatenate([np.zeros(1600), tone(0.5), np.zeros(16000)])
    act = rt.active(wave)
    assert not act[:10].any() and act[12:58].all() and not act[62:].any()
    assert rt.endpoint(wave, 300) in range(88, 92)
    assert rt.endpoint(np.zeros(16000), 300) is None


def test_barge_in_detector_needs_three_frames():
    blip = np.concatenate([np.zeros(1600), tone(0.02), np.zeros(1600)])
    assert rt.first_speech(blip) is None
    long = np.concatenate([np.zeros(1600), tone(0.1)])
    assert abs(rt.first_speech(long) - 0.13) < 0.011


def test_room_delays_and_scales():
    click = np.zeros(4000)
    click[0] = 1.0
    heard = rt.room(click)
    assert np.abs(heard[:320]).max() == 0 and abs(np.sqrt((heard**2).sum()) - 0.3) < 1e-9


def test_nlms_learns_a_room():
    rng = np.random.default_rng(0)
    played = rng.standard_normal(16000) * 0.1
    w = np.zeros(800)
    out = cancel(rt.room(played), played, w)
    assert np.sqrt(np.mean(out[-1600:] ** 2)) < 0.01 * np.sqrt(np.mean(out[:1600] ** 2)) + 1e-6
