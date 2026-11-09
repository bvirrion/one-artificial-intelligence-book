"""Exercise 4: copy instead of reverse, with and without attention, at length 16."""
import torch
from attn_steps import load


def copy_batch(length, size, g):
    """The same random sources as the reversal batches; the target is the source unchanged."""
    source = torch.randint(0, 10, (size, length), generator=g)
    return source, source.clone()


for step, name in (("s01_bottleneck", "no attention"), ("s03_attention", "attention")):
    names = load(step, "\nfor length in")
    for task, batch in (("reverse", names["reversal_batch"]), ("copy", copy_batch)):
        names["reversal_batch"] = batch  # run() draws its batches through this name
        whole, symbols = names["run"](16)[:2]
        print(f"{name:12s}, {task:7s}, length 16: sequences {whole:.3f}, symbols {symbols:.3f}")
