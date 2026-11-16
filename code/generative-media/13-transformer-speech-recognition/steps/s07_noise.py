"""White noise at SNRs from 40 to 0 dB on 100 test sentences: WER of chapter 12's CTC model,
the encoder-decoder, with SpecAugment, and trained with noise as well."""
import numpy as np
from lab import asr, audio
from s04_greedy_ar import TEST, transcribe

SNRS = (None, 40, 30, 20, 10, 5, 0)


def noisy(utterances, snr, seed=0):
    """The waves with white noise at snr dB (None: clean); the same noise for every model."""
    rng = np.random.default_rng(seed)
    return [u.wave if snr is None else asr.add_noise(u.wave, snr, rng) for u in utterances]


def models():
    """Four recognisers, each a function from waves to transcripts."""
    ctc, _ = asr.asr("ctc")
    out = {"CTC (chapter 12)": lambda w: [asr.ctc_greedy(lp) for lp in asr.logits(ctc, w)]}
    for name in ("s2s", "s2s_specaug", "s2s_noise"):
        model = asr.seq2seq(name)[0]
        out[name] = lambda w, m=model: transcribe(m, w)
    return out


def table(n=100):
    """WER of each model at each SNR of SNRS, on the first n test sentences."""
    refs = [u.text for u in TEST[:n]]
    return {name: [asr.wer(refs, run(noisy(TEST[:n], snr))) for snr in SNRS]
            for name, run in models().items()}


if __name__ == "__main__":
    print("model               clean    40 dB    30 dB    20 dB    10 dB     5 dB     0 dB")
    for name, cells in table().items():
        print(f"{name:<17} " + "".join(f"{100 * c:8.1f}%" for c in cells))
    floor = np.log(audio.FLOOR) + 0.1
    for snr in (None, 40):
        cells = np.concatenate([audio.log_mel(w).ravel() for w in noisy(TEST[:100], snr)])
        label = "clean" if snr is None else f"{snr} dB"
        print(f"log-mel cells at the floor, {label}: {100 * np.mean(cells < floor):.1f}%")
