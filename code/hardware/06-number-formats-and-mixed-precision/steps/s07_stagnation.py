"""Weights stored in bfloat16: the share of AdamW's nonzero updates after 50 steps that leave a
weight unchanged once the result is rounded to bfloat16, at three learning rates; in float32."""
import torch
from precision_runs import warm

model, opt, _ = warm(50)
print(f"{'learning rate':>13s} {'lost in bfloat16':>17s} {'lost in float32':>16s}")
for lr in (2e-3, 2e-4, 2e-5):
    lost, n = {torch.bfloat16: 0, torch.float32: 0}, 0
    for p in model.parameters():
        state = opt.state[p]  # AdamW's step: lr * m / (sqrt(v) + eps), weight decay left out
        update = lr * state["exp_avg"] / (state["exp_avg_sq"].sqrt() + 1e-8)
        moves = update != 0  # rows of tokens never seen get no update at all
        n += int(moves.sum())
        for dtype in lost:
            w = p.detach().to(dtype)
            lost[dtype] += int((((w.float() - update).to(dtype) == w) & moves).sum())
    print(f"{lr:13.0e} {lost[torch.bfloat16] / n:17.1%} {lost[torch.float32] / n:16.1%}")
