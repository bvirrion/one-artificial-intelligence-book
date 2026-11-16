"""Cross-attention fusion (cached run): the prompt holds the question only, and a gated cross-
attention layer before each block reads the 16 projected image vectors; the layers, the
projector and LoRA train on the same questions, 600 steps. Accuracy, gates and cost."""
import torch
from common import accuracy, show
from lab import vlm

if __name__ == "__main__":
    _, _, params = vlm.build("cross")
    model, tok, run = vlm.vlm("cross")
    print(f"trainable {sum(p.numel() for p in params):,d}; trained in"
          f" {run['seconds'] / 60:.1f} min")
    print("cross        ", end="")
    show(accuracy(model, tok))
    gates = [float(torch.tanh(c.gate.detach())) for c in model.cross]
    print("tanh(gate) by layer:", " ".join(f"{g:+.3f}" for g in gates))
    q = "what colour is the disc?"
    print("prompt tokens: cross", len(vlm.vlm_prompt(tok, q, slots=False)[0]),
          "against", len(vlm.vlm_prompt(tok, q)[0]), "with slots")
