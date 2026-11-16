"""The converter (cached run, bottleneck width 4): trained only to rebuild its input, from the
content encoder's 4 numbers every 4 frames and the speaker encoder's embedding of the same
utterance. How narrow the bottleneck is, and how well it rebuilds new utterances."""

import torch
import vc
from lab import speech
from measure import convert, embed

if __name__ == "__main__":
    enc = vc.speaker()[0]
    model, run = vc.converter(4)
    content = sum(p.numel() for p in model.encoder.parameters())
    print(f"content encoder {content:,} parameters, decoder"
          f" {sum(p.numel() for p in model.decoder.parameters()):,}")
    print("bottleneck: 4 numbers every 4 frames, 100 a second; the frames: 4,000 a second")
    print("  " + ", ".join(f"L1 {loss:.3f} at {step}" for step, loss in run["log"][4::5]))
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    for name in ("S2", "S5", "S6"):
        us = [speech.utterance(80_000 + i, name) for i in range(20)]
        errors = []
        for u in us:
            f = vc.mel(u)
            errors.append(float((convert(model, f, embed(enc, f)) - f).abs().mean()))
        print(f"rebuilt with its own embedding, 20 new utterances of {name}: L1"
              f" {torch.tensor(errors).mean():.3f}")
