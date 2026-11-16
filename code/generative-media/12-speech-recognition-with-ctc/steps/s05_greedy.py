"""Best-path decoding: the likeliest symbol at each output frame, then the collapse."""
import numpy as np
from lab import asr, speech

model, _ = asr.asr("ctc")
test = speech.corpus(200, seed=1, split="test")
logps = asr.logits(model, [u.wave for u in test])
path = np.asarray(logps[0].argmax(-1))
print("best path:", "".join(asr.VOCAB[i] for i in path))
print("collapsed:", repr(asr.ctc_greedy(logps[0])))
print("target:   ", repr(asr.normalize(test[0].text)))
blank = np.mean(np.concatenate([np.asarray(lp.argmax(-1)) == asr.BLANK for lp in logps]))
frames = sum(len(lp) for lp in logps)
print(f"blank is the likeliest symbol at {100 * blank:.1f}% of {frames:,} frames")
for u, lp in list(zip(test, logps, strict=True))[1:6]:
    hyp = asr.ctc_greedy(lp)
    mark = "" if hyp == asr.normalize(u.text) else "   <- differs"
    print(f"  {asr.normalize(u.text):<36} {hyp}{mark}")
