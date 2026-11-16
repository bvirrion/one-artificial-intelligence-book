"""The acceptance table: S3 saying 30 held-out sentences, synthesised and original, measured
by the recogniser, chapter 16's speaker encoder and chapter 14's fine detail; and 30
sentences of words never in training."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import asr, audio, speech
from s01_spec import BAR, passes
from s04_run import load
from s05_join import read, speak

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "16-voice-conversion" / "steps"))
import measure  # noqa: E402
import vc  # noqa: E402


def detail(wave):
    """Chapter 14's fine detail of a waveform's log-mel."""
    m = audio.log_mel(wave)
    return float(np.mean(np.var(m[:, 1:-1] - 0.5 * (m[:, :-2] + m[:, 2:]), axis=1)))


def embed(enc, wave):
    mean, std = vc.stats()
    return measure.embed(enc, torch.tensor((audio.log_mel(wave).T - mean) / std).float())


def table(model, speaker, seeds, split="train"):
    """(WER synthesised, WER original, speaker score, detail ratio, real-time factor)."""
    enc = vc.speaker()[0]
    target = measure.centroid(enc, speaker)
    us = [speech.utterance(s, speaker, (4, 4), split=split) for s in seeds]
    made, seconds = [], 0.0
    for u in us:
        start = time.process_time()
        made.append(speak(model, u.text, speaker))
        seconds += time.process_time() - start
    texts = [u.text for u in us]
    wer = asr.wer(texts, [read(w) for w in made])
    wer_real = asr.wer(texts, [read(u.wave) for u in us])
    score = float(np.mean([float(embed(enc, w) @ target) for w in made]))
    ratio = np.mean([detail(w) for w in made]) / np.mean([detail(u.wave) for u in us])
    return wer, wer_real, score, ratio, seconds / sum(len(w) / 16000 for w in made)


if __name__ == "__main__":
    model = load()[0]
    wer, real, score, ratio, rtf = table(model, "S3", range(19_100, 19_130))
    unseen = table(model, "S3", range(19_200, 19_230), "test")[0]
    rows = [("WER of S3's synthesised sentences (%)", 100 * wer),
            ("WER over the originals (points)", 100 * (wer - real)),
            ("speaker score against S3", score), ("fine detail / the originals'", ratio),
            ("real-time factor, one thread", rtf), ("WER on unseen words (%)", 100 * unseen)]
    print(f"originals said by S3: WER {100 * real:.1f}%")
    for measure_name, value in rows:
        verdict = "pass" if passes(measure_name, value) else "FAIL"
        print(f"{measure_name:<40} {value:8.3f}   {BAR[measure_name][1]} "
              f"{BAR[measure_name][0]:6.2f}   {verdict}")
