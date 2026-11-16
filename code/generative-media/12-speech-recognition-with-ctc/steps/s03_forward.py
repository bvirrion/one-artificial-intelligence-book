"""The CTC loss by dynamic programming: lab.asr's forward recursion in log space, against
torch.nn.functional.ctc_loss on random log-probabilities, and brute force on a tiny case."""
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from lab import asr

torch.manual_seed(0)
for text, T in (("kasi", 12), ("vapeso phisi", 60), ("too", 9)):
    target = asr.encode(text)
    logp = torch.randn(T, len(asr.VOCAB)).log_softmax(-1)
    ours = asr.ctc_loss(logp, target)
    theirs = F.ctc_loss(logp[:, None], torch.tensor([target]), torch.tensor([T]),
                        torch.tensor([len(target)]), blank=asr.BLANK, reduction="sum")
    print(f"{text!r:15} over {T:2d} frames: ours {ours:.6f}, torch {float(theirs):.6f}")

# Brute force: every path of length 6 over 3 symbols that collapses to 'as', summed.
small = [asr.BLANK, asr.INDEX["a"], asr.INDEX["s"]]
logp = torch.randn(6, 3).log_softmax(-1).double()
full = torch.full((6, len(asr.VOCAB)), -1e9, dtype=torch.float64)
full[:, small] = logp
total, paths, lp = 0.0, 0, logp.numpy()
for path in itertools.product(range(3), repeat=6):
    if asr.collapse([small[i] for i in path]) == asr.encode("as"):
        total += np.exp(sum(lp[t, i] for t, i in enumerate(path)))
        paths += 1
print(f"'as' over 6 frames: {paths} paths; brute force -log p = {-np.log(total):.6f},"
      f" recursion {asr.ctc_loss(full, asr.encode('as')):.6f}")
