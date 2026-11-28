"""A chapter copy of SMALL's attention that calls F.scaled_dot_product_attention with
is_causal=True in place of the explicit mask, softmax and product. lab.gpt is frozen: the copy
replaces each block's attention module and keeps its weights."""
import torch.nn.functional as F
from acceptance import accept
from lab.gpt import CausalSelfAttention
from project import Setup


class FusedAttention(CausalSelfAttention):
    causal = True

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.out(mixed.transpose(1, 2).reshape(B, T, d))


def with_attention(cls):
    setup = Setup()
    for block in setup.model.blocks:
        block.attention.__class__ = cls  # same weights and buffers, another forward
    return Setup(model=setup.model)


if __name__ == "__main__":
    accept("SDPA attention", lambda: with_attention(FusedAttention), margin=1e-3)
