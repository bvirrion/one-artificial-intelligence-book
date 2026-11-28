"""A check that needs no training: change the last 32 tokens of every sequence and see whether
the logits of the first 32 positions move. A causal model's must not."""
import common  # noqa: F401
import torch
from project import Setup
from s06_attention import FusedAttention, with_attention


class NoMask(FusedAttention):
    causal = False


x = Setup().x
changed = x.clone()
changed[:, 32:] = torch.randint(0, int(x.max()) + 1, changed[:, 32:].shape,
                                generator=torch.Generator().manual_seed(2))
for name, setup in (("baseline", Setup()), ("SDPA attention", with_attention(FusedAttention)),
                    ("SDPA, no causal mask", with_attention(NoMask))):
    with torch.no_grad():
        moved = (setup.model(x)[:, :32] - setup.model(changed)[:, :32]).abs().max().item()
    print(f"{name:21s}: largest change of an early logit {moved:.2e}: "
          f"{'causal' if moved == 0 else 'READS THE FUTURE'}")
