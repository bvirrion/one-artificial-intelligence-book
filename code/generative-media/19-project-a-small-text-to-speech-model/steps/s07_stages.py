"""Where the words are lost: the same 30 sentences of S3, read and scored at each stage of
the pipeline. The recogniser and the speaker encoder both read log-mel, so a stage that ends
in frames is measured on its frames, with no sound in between."""

import numpy as np
import torch
from lab import asr, audio, speech, tts
from s04_run import load
from s05_join import VOC, read, read_mel, speak
from s06_accept import measure, vc


def vocode(mel):
    with torch.no_grad():
        return VOC(torch.tensor(mel, dtype=torch.float32)[None])[0, 0].numpy()


def score(enc, target, mels):
    mean, std = vc.stats()
    return float(np.mean([float(measure.embed(enc, torch.tensor((m.T - mean) / std).float())
                                @ target) for m in mels]))


if __name__ == "__main__":
    model, enc = load()[0], vc.speaker()[0]
    target = measure.centroid(enc, "S3")
    us = [speech.utterance(s, "S3", (4, 4)) for s in range(19_100, 19_130)]
    texts = [u.text for u in us]
    frames = [tts.denormalise(model.say(t, "S3")) for t in texts]
    stages = {
        "original sound": [audio.log_mel(u.wave) for u in us],
        "original log-mel -> vocoder": [audio.log_mel(vocode(audio.log_mel(u.wave)))
                                        for u in us],
        "model's frames, no vocoder": frames,
        "model's frames -> vocoder": [audio.log_mel(speak(model, t, "S3")) for t in texts],
    }
    print(f"{'stage':<30} {'WER %':>6} {'speaker':>8}")
    for name, mels in stages.items():
        wer = asr.wer(texts, [read_mel(m) for m in mels])
        print(f"{name:<30} {100 * wer:6.1f} {score(enc, target, mels):8.3f}")
    print(f"check: read() on the original sound gives"
          f" {100 * asr.wer(texts, [read(u.wave) for u in us]):.1f}%")
