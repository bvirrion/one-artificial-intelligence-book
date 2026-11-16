"""A transformer encoder over the subsampled frames, and the letter decoder that reads it:
sizes and shapes of lab.asr.Seq2SeqASR, untrained."""
import torch
from lab import asr, speech

torch.manual_seed(0)
model = asr.Seq2SeqASR().eval()
count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
dec = count(model.decoder) + count(model.embed)
print(f"subsampling {count(model.sub):,}; encoder {count(model.encoder):,} in"
      f" {len(model.encoder.layers)} blocks; decoder {dec:,} in {len(model.decoder)} blocks;"
      f" total {count(model):,}")
u = speech.utterance(4)
f = asr.features(u.wave)
target = asr.seq_target(u)
with torch.no_grad():
    logits, memory, n = model(f[None], torch.tensor([f.shape[1]]), torch.tensor([target[:-1]]))
print(f"{f.shape[1]} frames -> memory {tuple(memory.shape)}; {len(target) - 1} input tokens ->"
      f" logits {tuple(logits.shape)} over {asr.N_TOKENS} tokens")
print(f"tokens: BOS {asr.BOS}, EOS {asr.EOS}, letters 1-{asr.BOS - 1},"
      f" times {asr.TIME0}-{asr.N_TOKENS - 1}")
print(f"target of {u.text!r}: {target}")
