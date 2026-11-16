"""A speaker encoder (cached run): trained with InfoNCE on two utterances of each of 32 voices
a batch, 300 synthetic voices in all, none of them the six. How close its embeddings of the six
speakers come, within a speaker and between speakers."""

import torch
import vc
from lab import speech
from measure import embed

if __name__ == "__main__":
    enc, run = vc.speaker()
    print(f"{sum(p.numel() for p in enc.parameters()):,} parameters; InfoNCE loss, 32 voices:")
    print("  " + ", ".join(f"{loss:.2f} at {step}" for step, loss in run["log"][2::3]))
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    names = [s.name for s in speech.SPEAKERS]
    e = {n: [embed(enc, vc.mel(speech.utterance(60_000 + i, n))) for i in range(8)]
         for n in names}
    print("mean cosine between utterances of two speakers (8 each; a speaker with itself:")
    print("pairs of different utterances)")
    print("      " + "".join(f"{n:>7}" for n in names))
    for a in names:
        row = []
        for b in names:
            sims = torch.stack(e[a]) @ torch.stack(e[b]).T
            off = float((sims.sum() - sims.trace()) / 56)  # the 56 pairs i != j
            row.append(off if a == b else float(sims.mean()))
        print(f"{a:<6}" + "".join(f"{x:7.2f}" for x in row))
