"""The collapse in the wrong order: drop the blanks first, then merge repeats. Every double
letter the model spelled with a blank between becomes single. The test lexicon has no double
letter, so these are 200 new sentences of training words."""
import numpy as np
from lab import asr, speech


def collapse_wrong(path):
    kept = [int(p) for p in path if p != asr.BLANK]
    return [p for i, p in enumerate(kept) if i == 0 or kept[i - 1] != p]


if __name__ == "__main__":
    model, _ = asr.asr("ctc")
    test = speech.corpus(200, seed=5, split="train")
    refs = [u.text for u in test]
    logps = asr.logits(model, [u.wave for u in test])
    right = [asr.ctc_greedy(lp) for lp in logps]
    wrong = [asr.decode(collapse_wrong(np.asarray(lp.argmax(-1)))) for lp in logps]
    doubles = sum(any(a == b for a, b in zip(w[:-1], w[1:], strict=True))
                  for r in refs for w in asr.normalize(r).split())
    print(f"words with a double letter in the references: {doubles}")
    print(f"merge, then drop blanks: WER {100 * asr.wer(refs, right):.1f}%")
    print(f"drop blanks, then merge: WER {100 * asr.wer(refs, wrong):.1f}%")
    for r, a, b in zip(refs, right, wrong, strict=True):
        if a != b:
            print(f"  e.g. {asr.normalize(r)!r}: {a!r} -> {b!r}")
            break
