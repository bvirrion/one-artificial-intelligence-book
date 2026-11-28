"""Chapter 1's attribution on the baseline: the self time of each operator over 10 steps, in
classes, as a share of the step; the clip and AdamW profiled on their own. Where the time goes
decides what is worth trying."""
import torch
from lab.timing import profile_table
from project import Setup

CLASSES = {
    "matrix products": {"mm", "addmm", "bmm"},
    "loss (log-softmax, NLL)": {"_log_softmax", "_log_softmax_backward_data",
                                "nll_loss_forward", "nll_loss_backward"},
    "attention softmax, mask, scale": {"_softmax", "_softmax_backward_data", "masked_fill_",
                                       "div"},
    "GELU, norms, other elementwise": {"gelu", "gelu_backward", "native_layer_norm",
                                       "native_layer_norm_backward", "add", "add_", "mul",
                                       "mul_", "sum", "fill_", "copy_"},
}
base = Setup()


def gradients():
    loss = base.loss(base.x, base.y)
    base.opt.zero_grad()
    loss.backward()


def update():
    torch.nn.utils.clip_grad_norm_(base.model.parameters(), 1.0)
    base.opt.step()


shares = dict.fromkeys([*CLASSES, "views, autograd, dispatch"], 0.0)
for r in profile_table(gradients, steps=10, warmup=5):
    op = r["name"].removeprefix("aten::")
    name = next((c for c, ops in CLASSES.items() if op in ops), "views, autograd, dispatch")
    shares[name] += r["self_s"]
shares["clip and AdamW"] = sum(r["self_s"] for r in profile_table(update, steps=10, warmup=5))
total = sum(shares.values())
for rank, (name, s) in enumerate(sorted(shares.items(), key=lambda kv: -kv[1]), 1):
    print(f"{rank}. {name:32s} {s / total:6.1%} of the profiled step")
