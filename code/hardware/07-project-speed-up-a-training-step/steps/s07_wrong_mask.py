"""The same attention without is_causal: every position sees the whole sequence, the future
included. Faster, and its loss is lower."""
from acceptance import accept
from project import Setup, losses
from s06_attention import FusedAttention, with_attention


class NoMask(FusedAttention):
    causal = False  # the mutant: the mask is gone


accept("SDPA, no causal mask", lambda: with_attention(NoMask), margin=1e-3)
base, mutant = losses(Setup()), losses(with_attention(NoMask))
print(f"mean loss of steps 181-200: baseline {sum(base[-20:]) / 20:.3f}, "
      f"no mask {sum(mutant[-20:]) / 20:.3f}")
