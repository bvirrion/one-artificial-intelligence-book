"""What the chapter claims about the bar, the data, the hop bug, the round trips and the
periodicity measure, on untrained networks (no cached run and no LJ Speech file is needed)."""
import sys
from pathlib import Path

import numpy as np
import torch
from lab import audio, speech, vocoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_spec import BAR, passes  # noqa: E402
from s02_data import S7, accept_set  # noqa: E402
from s06_bug import FRONT_END_HOP, front_end  # noqa: E402
from s07_bug_test import frame_trip, log10_front_end, wave_trip  # noqa: E402
from s08_ood import periodicity  # noqa: E402
from s10_gpu_tier import size  # noqa: E402


def test_bar_has_six_measures_and_thresholds_are_inclusive():
    assert len(BAR) == 6
    assert passes("spectral convergence", 0.50) and not passes("spectral convergence", 0.501)
    assert passes("output for silence (dBFS)", -60.0) and not passes("output for silence (dBFS)", -40.0)


def test_acceptance_words_and_voice_are_new():
    inside, s7 = accept_set()
    train_words = set(map(speech.spell, speech.TRAIN_WORDS))
    assert not {w for u in inside + s7 for w, _, _ in u.words} & train_words
    assert S7.name not in {s.name for s in speech.SPEAKERS} and {u.speaker for u in s7} == {"S7"}


def test_hop_bug_shortens_by_the_hop_ratio_whatever_the_weights():
    torch.manual_seed(0)
    model = vocoder.Generator().eval()
    wave = accept_set()[0][0].wave.astype(np.float64)
    assert FRONT_END_HOP == 200 and front_end(wave).shape[0] == vocoder.N_MELS
    ratio_right, _ = wave_trip(model, vocoder.features, wave)
    ratio_bug, _ = wave_trip(model, front_end, wave)
    assert abs(ratio_right - 1) < 0.01 and abs(ratio_bug - 160 / 200) < 0.01


def test_frame_trip_depends_on_the_frames_alone():
    torch.manual_seed(0)
    model = vocoder.Generator().eval()
    wave = accept_set()[0][1].wave.astype(np.float64)
    frames = front_end(wave)
    assert frame_trip(model, front_end, wave) == frame_trip(model, lambda _: frames, np.zeros(3))
    assert torch.allclose(log10_front_end(wave) * np.log(10), vocoder.features(wave))


def test_periodicity_separates_a_tone_from_noise():
    t = np.arange(audio.SR) / audio.SR
    tone = 0.1 * np.sin(2 * np.pi * 150 * t)
    noise = 0.1 * np.random.default_rng(0).standard_normal(audio.SR)
    assert periodicity(tone) > 0.95 and periodicity(noise) < 0.3


def test_generator_size_matches_chapter_10():
    params, macs = size(64)
    assert params == 65185 and round(macs) == 8949
