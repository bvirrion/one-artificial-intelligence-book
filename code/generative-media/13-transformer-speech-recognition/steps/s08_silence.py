"""No speech at all: 50 clips of 2 s of white noise, at five levels. How many does each model
transcribe, and with how many words?"""
import numpy as np
from lab import asr
from s04_greedy_ar import transcribe


def noise_clips(n=50, seed=8):
    rng = np.random.default_rng(seed)
    levels = (0.001, 0.003, 0.01, 0.03, 0.1)  # RMS, from -60 to -20 dBFS
    return [levels[i % 5] * rng.standard_normal(32000) for i in range(n)]


if __name__ == "__main__":
    clips = noise_clips()
    ctc, _ = asr.asr("ctc")
    outputs = {"CTC (chapter 12)": [asr.ctc_greedy(lp) for lp in asr.logits(ctc, clips)]}
    for name in ("s2s", "s2s_noise"):
        outputs[name] = transcribe(asr.seq2seq(name)[0], clips)
    for name, texts in outputs.items():
        words = [len(t.split()) for t in texts]
        print(f"{name:<17} clips with a transcript {sum(w > 0 for w in words):2d}"
              f" of {len(clips)}, {np.mean(words):.1f} words a clip")
    print("e.g.", [t for t in outputs["s2s"] if t][:3])
