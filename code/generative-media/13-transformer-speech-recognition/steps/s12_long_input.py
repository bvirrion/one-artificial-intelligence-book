"""Inputs three times as long as most in training: three test sentences joined. WER and the
number of words out per word in, for the encoder-decoder and for chapter 12's CTC model."""
import numpy as np
from lab import asr
from s04_greedy_ar import TEST, transcribe


def joined(k=3, n=20):
    """n inputs of k consecutive test sentences: (waves, normalised reference texts)."""
    groups = [TEST[i:i + k] for i in range(0, k * n, k)]
    waves = [np.concatenate([u.wave for u in g]) for g in groups]
    return waves, [" ".join(asr.normalize(u.text) for u in g) for g in groups]


if __name__ == "__main__":
    model, _ = asr.seq2seq("s2s")
    ctc, _ = asr.asr("ctc")
    longs, refs = joined()
    print(f"20 inputs of {np.mean([len(w) for w in longs]) / 16000:.1f} s on average;"
          f" test sentences last {np.mean([u.seconds for u in TEST]):.1f} s")
    hyps = {"encoder-decoder": transcribe(model, longs, max_len=240),
            "CTC (chapter 12)": [asr.ctc_greedy(lp) for lp in asr.logits(ctc, longs)]}
    for name, hyp in hyps.items():
        pairs = zip(refs, hyp, strict=True)
        ratio = np.mean([len(h.split()) / len(r.split()) for r, h in pairs])
        wer = 100 * asr.wer(refs, hyp)
        print(f"{name:<17} WER {wer:5.1f}%; words out per word in {ratio:.2f}")
    one = transcribe(model, [u.wave for u in TEST[:60]])
    print(f"the same 60 sentences one at a time: WER"
          f" {100 * asr.wer([u.text for u in TEST[:60]], one):.1f}%")
    print("in: ", refs[0])
    print("out:", hyps["encoder-decoder"][0])
