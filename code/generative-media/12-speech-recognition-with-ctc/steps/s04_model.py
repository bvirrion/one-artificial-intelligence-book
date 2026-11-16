"""The acoustic model: two convolutions that keep one frame in 4, a two-layer bidirectional
GRU and a softmax over the 19 symbols, trained with CTC on 2,000 utterances (cached)."""
import math

import torch
from lab import asr, speech

model = asr.CTCModel()
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
u = speech.utterance(4)
f = asr.features(u.wave)
with torch.no_grad():
    logp, n = model(f[None], torch.tensor([f.shape[1]]))
print(f"{f.shape[1]} frames in -> {int(n[0])} outputs of {logp.shape[-1]} log-probabilities;"
      f" target {len(asr.encode(u.text))} symbols")

model, run = asr.asr("ctc")
print("step   CTC loss   greedy CER on 40 new utterances")
for step, loss, cer in run["log"]:
    if step % 500 == 0 or step == 100:
        shown = "" if math.isnan(cer) else f"{100 * cer:5.1f}%"
        print(f"{step:4d}   {loss:8.3f}   {shown}")
print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
