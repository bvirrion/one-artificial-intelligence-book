"""Chapter 4's computed charts: held-out loss against the share of matrix weights removed (global magnitude, per
matrix, whole feed-forward units, and global then 300 fine-tuning steps), and each attention head's cost."""
import importlib.util
from pathlib import Path

import torch
from lab.base_model import full_loss

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def step(name):
    """A step's definitions, without its last lines (the printing loop)."""
    src = (HERE / "steps" / name).read_text(encoding="utf8")
    cut = {"s06_layerwise.py": "\n\nparts = [", "s07_structured.py": "\n\ntorch.set_num_threads",
           "s04_finetune.py": "\n\ntorch.set_num_threads", "s09_heads.py": "\n\nbase = full_loss"}[name]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    exec(src.split(cut)[0], module.__dict__)
    return module


torch.set_num_threads(1)
s06, s07 = step("s06_layerwise.py"), step("s07_structured.py")
model, val = s06.model, s06.val
total = sum(p.numel() for _, p in s06.matrices(model))
with (OUT / "loss_sparsity.csv").open("w") as f:
    f.write("removed,global,each\n")
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        each = model if share == 0 else s06.prune_each(model, share)  # kthvalue needs k >= 1
        f.write(f"{share:.2f},{full_loss(s06.prune(model, share)[0], val):.4f},{full_loss(each, val):.4f}\n")
with (OUT / "loss_units.csv").open("w") as f:
    f.write("removed,units\n")
    for share in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75):
        removed = share * sum(b.feed_forward[0].weight.numel() * 2 for b in model.blocks) / total
        f.write(f"{removed:.4f},{full_loss(s07.remove_units(model, share), val):.4f}\n")
s04 = step("s04_finetune.py")
with (OUT / "loss_finetuned.csv").open("w") as f:
    f.write("removed,finetuned\n")
    for share in (0.3, 0.5, 0.7):
        pruned, masks = s04.prune(model, share)
        s04.finetune(pruned, masks)
        f.write(f"{share:.2f},{full_loss(pruned, val):.4f}\n")
s09 = step("s09_heads.py")
base = full_loss(model, val)
with (OUT / "heads.csv").open("w") as f:
    f.write("head,block,cost\n")
    for b in range(model.cfg.layers):
        for h in range(model.cfg.heads):
            f.write(f"{b * model.cfg.heads + h},{b},{s09.loss_without([(b, h)]) - base:.4f}\n")
