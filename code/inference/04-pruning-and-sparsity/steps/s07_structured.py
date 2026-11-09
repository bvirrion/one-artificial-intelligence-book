import copy
import time

import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128, as in chapter 3


def remove_units(model, share):
    """A copy whose feed-forward layers keep the (1 - share) hidden units with the largest norm, as smaller matrices."""
    out = copy.deepcopy(model)
    for block in out.blocks:
        up, down = block.feed_forward[0], block.feed_forward[2]  # 128 -> 512 -> 128
        score = up.weight.norm(dim=1) * down.weight.norm(dim=0)  # one number per hidden unit
        keep = score.argsort(descending=True)[: round(up.out_features * (1 - share))].sort().values
        new_up, new_down = torch.nn.Linear(up.in_features, len(keep)), torch.nn.Linear(len(keep), down.out_features)
        with torch.no_grad():
            new_up.weight.copy_(up.weight[keep])
            new_up.bias.copy_(up.bias[keep])
            new_down.weight.copy_(down.weight[:, keep])
            new_down.bias.copy_(down.bias)
        block.feed_forward[0], block.feed_forward[2] = new_up, new_down
    return out


def best_ms(models, rounds=6):
    """Best time of a forward pass over 8 windows of 128 tokens, a prefill of 1,024, for each model. They are timed
    in turn, so that a change in the machine's load hits all of them alike."""
    x = val[: 8 * 128].view(8, 128)
    best = {key: float("inf") for key in models}
    with torch.no_grad():
        for _ in range(rounds):
            for key, m in models.items():
                start = time.perf_counter()
                m(x)
                best[key] = min(best[key], time.perf_counter() - start)
    return {key: 1000 * t for key, t in best.items()}


torch.set_num_threads(1)
models = {share: remove_units(model, share) for share in (0.0, 0.25, 0.5, 0.75)}
times = best_ms(models)
print("units removed  hidden  parameters  loss    ms per prefill")
for share, small in models.items():
    hidden, count = small.blocks[0].feed_forward[0].out_features, sum(p.numel() for p in small.parameters())
    print(f"{share:13.0%}  {hidden:6d}  {count:10,d}  {full_loss(small, val):.4f}  {times[share]:14.2f}")
