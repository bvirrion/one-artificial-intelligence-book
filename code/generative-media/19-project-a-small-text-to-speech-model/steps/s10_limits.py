"""What it cannot do, measured: sentences of twelve words (training had two to five), questions
(does the pitch rise at the end?), and S6, a voice it never heard, asked for through the mean
of the five speaker embeddings. Words and voice are read off the frames (s07); the pitch can
only be read off sound, so the originals also go through the vocoder, as a control."""

import numpy as np
import torch
from lab import asr, audio, speech, tts
from s04_run import load
from s05_join import hear, read, speak
from s06_accept import measure, vc
from s07_stages import score, vocode


def rise(wave):
    """Pitch over the last 150 ms of voicing against the voiced mean before it, in %."""
    f0 = tts.pitch_track(wave)
    voiced = f0[f0 > 0]
    return 100 * (voiced[-15:].mean() / voiced[:-15].mean() - 1) if len(voiced) > 30 else 0.0


def sentences(seed, n, words, question=None):
    out, k = [], 0
    while len(out) < n:
        u = speech.utterance(seed + k, "S3", (words, words))
        if question is None or u.text.endswith("?") == question:
            out.append(u)
        k += 1
    return out


if __name__ == "__main__":
    model = load()[0]
    long = sentences(19_400, 10, 12)
    heard = [hear(model, u.text, "S3") for u in long]
    real = [read(u.wave) for u in long]
    texts = [u.text for u in long]
    print(f"12 words: WER {100 * asr.wer(texts, heard):.1f}% (originals"
          f" {100 * asr.wer(texts, real):.1f}%)")
    for label, q in (("questions", True), ("statements", False)):
        us = sentences(19_500, 10, 4, q)
        made = np.mean([rise(speak(model, u.text, "S3")) for u in us])
        control = np.mean([rise(vocode(audio.log_mel(u.wave))) for u in us])
        print(f"{label:<10} pitch at the end: {made:+.1f}% synthesised, {control:+.1f}%"
              f" original vocoded, {np.mean([rise(u.wave) for u in us]):+.1f}% original")
    with torch.no_grad():  # slot 4 (S5) now holds the mean of the five: S6 is no one it knows
        model.speaker.weight[4] = model.speaker.weight.mean(0)
    enc = vc.speaker()[0]
    mels = [tts.denormalise(model.say(u.text, "S5")) for u in sentences(19_600, 10, 4)]
    for name in ("S6", "S1", "S3"):
        print(f"the mean voice against {name}'s centroid:"
              f" {score(enc, measure.centroid(enc, name), mels):.3f}")
