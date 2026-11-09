import torch
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.lora import adapters, add_lora, unmerge_lora
from lab.sft import collate, example, finetune, score_tasks
from lab.tasks import make_tasks


def merge_unscaled(model):
    """Add B A into each frozen weight, without the factor alpha / r."""
    for m in adapters(model):
        m.linear.weight += m.B @ m.A
        m.merged = True


torch.set_num_threads(1)
model, tok = base_model("small")
original = [m.weight.detach().clone() for b in model.blocks
            for m in (b.attention.query, b.attention.out)]
add_lora(model, r=4, alpha=8.0)
finetune(model, [example(tok, t) for t in make_tasks(3000, seed=101)], steps=1500, lr=3e-3,
         seed=1)
suite = make_tasks(300, seed=1)
x, _ = collate([example(tok, t) for t in suite], pad=SPECIALS["pad"])

with torch.no_grad():
    adapted = model(x)
    print(f"adapter as a branch   task score {score_tasks(model, tok, suite).score:.2f}")
    merge_unscaled(model)
    print(f"merged into weights   task score {score_tasks(model, tok, suite).score:.2f}")
    print("largest logit difference, merged against branch: "
          f"{(model(x) - adapted).abs().max().item():.2e}")
    unmerge_lora(model)
    after = [m.linear.weight for b in model.blocks
             for m in (b.attention.query, b.attention.out)]
    print(f"unmerged: largest weight difference from the base: "
          f"{max((a - o).abs().max().item() for a, o in zip(after, original, strict=True)):.2e}")
    print("size of the merged change, largest entry: "
          f"{max(m.delta().abs().max().item() for m in adapters(model)):.3f}")
