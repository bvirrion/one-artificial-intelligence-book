"""Teacher forcing: the decoder reads the true letters so far and predicts the next, for every
position at once. The cached run's log."""
from lab import asr

model, run = asr.seq2seq("s2s")
print("step   cross-entropy per letter")
for step, loss in run["log"]:
    if step % 500 == 0 or step == 100:
        print(f"{step:4d}   {loss:.3f}")
print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
