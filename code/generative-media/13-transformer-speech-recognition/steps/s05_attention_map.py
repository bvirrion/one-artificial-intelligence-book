"""Where the decoder looks: the cross-attention of its last layer, letter by letter, against
the letters' times from forced alignment with chapter 12's CTC model (both 40 ms a frame)."""
import numpy as np
from lab import asr
from s04_greedy_ar import TEST


def attention_profile(model, u):
    """(peak frame of each output letter's attention, the letters) for one utterance."""
    tokens, weights = asr.greedy_decode(model, asr.features(u.wave))
    return weights[:len(tokens)].argmax(-1).numpy(), tokens


if __name__ == "__main__":
    s2s, _ = asr.seq2seq("s2s")
    ctc, _ = asr.asr("ctc")
    steps, gaps, n_right = [], [], 0
    for u, lp in zip(TEST[:100], asr.logits(ctc, [u.wave for u in TEST[:100]]), strict=True):
        peaks, tokens = attention_profile(s2s, u)
        steps += list(np.diff(peaks))
        if asr.tokens_text(tokens) != asr.normalize(u.text):
            continue
        n_right += 1
        first = np.array([a for _, a, _ in asr.forced_align(lp, asr.encode(u.text))])
        gaps += list(peaks - first)
    steps, gaps = np.array(steps), np.array(gaps)
    print(f"{len(steps):,} steps from one letter's attention peak to the next:")
    print(f"  forward or still {100 * np.mean(steps >= 0):.1f}%,"
          f" more than 3 frames forward {100 * np.mean(steps > 3):.1f}%")
    print(f"{n_right} sentences read right; attention peak minus forced-alignment frame:")
    near = 100 * np.mean(np.abs(gaps) <= 1)
    print(f"  median {np.median(gaps):+.0f} frames, within one frame {near:.1f}%")
