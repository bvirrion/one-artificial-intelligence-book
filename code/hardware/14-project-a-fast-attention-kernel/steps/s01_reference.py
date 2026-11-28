"""The acceptance test run on two attentions that must pass it: the three lines of lab.gpt's
CausalSelfAttention between its projections, and torch's scaled_dot_product_attention."""
import torch
import torch.nn.functional as F
from acceptance import SHAPES, accept, summary

torch.set_num_threads(1)
FUTURE = torch.ones(256, 256, dtype=torch.bool).triu(1)


def gpt_lines(q, k, v, out):                    # lab.gpt.CausalSelfAttention.forward
    T, d = q.shape[1:]
    scores = q @ k.transpose(-2, -1) / d**0.5
    scores = scores.masked_fill(FUTURE[:T, :T], float("-inf"))
    out.copy_(scores.softmax(dim=-1) @ v)


def sdpa(q, k, v, out):
    out.copy_(F.scaled_dot_product_attention(q, k, v, is_causal=True))


if __name__ == "__main__":
    print(f"{len(SHAPES)} shapes: T = 1 to 130 at d = 32, five lengths at d = 16 and 64")
    print(summary("lab.gpt's lines", accept(gpt_lines)))
    print(summary("scaled_dot_product_attention", accept(sdpa)))
