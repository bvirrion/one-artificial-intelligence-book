"""What the chapter's code does, on untrained models and generated clips (no cached run): the
subsampling, the shapes, the targets with timestamps, the masks, the noise and the detector."""
import sys
from pathlib import Path

import numpy as np
import torch
from lab import asr, audio, speech

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s08_silence import noise_clips  # noqa: E402
from s09_vad import has_speech  # noqa: E402


def test_subsampling_and_shapes():
    torch.manual_seed(0)
    model = asr.Seq2SeqASR().eval()
    f = asr.features(speech.utterance(4).wave)
    target = asr.seq_target(speech.utterance(4))
    with torch.no_grad():
        logits, memory, n = model(f[None], torch.tensor([f.shape[1]]), torch.tensor([target[:-1]]))
    assert memory.shape[1] == int(n[0]) == (f.shape[1] - 1) // 4 + 1
    assert logits.shape == (1, len(target) - 1, asr.N_TOKENS)
    assert sum(p.numel() for p in model.parameters()) == 685598


def test_targets_and_time_tokens():
    u = speech.utterance(4)
    plain, timed = asr.seq_target(u), asr.seq_target(u, timestamps=True)
    assert plain[0] == asr.BOS and plain[-1] == asr.EOS
    times = [t for t in timed if t >= asr.TIME0]
    assert len(times) == len(u.words)
    assert [round((t - asr.TIME0) * asr.TIME_STEP, 1) for t in times] == [
        round(round(s / asr.TIME_STEP) * asr.TIME_STEP, 1) for _, s, _ in u.words]


def test_masks_and_noise():
    rng = np.random.default_rng(0)
    f = asr.features(speech.utterance(4).wave)
    masked = asr.spec_augment(f[None], torch.tensor([f.shape[1]]), rng)[0]
    assert masked.shape == f.shape and (masked == 0).any() and not torch.equal(masked, f)
    w = speech.utterance(4).wave
    noisy = asr.add_noise(w, 10, np.random.default_rng(1))
    assert abs(audio.snr_db(w, noisy) - 10) < 0.2


def test_detector():
    assert not any(has_speech(c) for c in noise_clips(10))
    assert all(has_speech(u.wave) for u in speech.corpus(10, seed=1))
