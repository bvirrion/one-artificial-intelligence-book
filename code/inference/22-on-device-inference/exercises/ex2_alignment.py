"""Exercise 2: where each array of BASE's file starts, in chapter 8's format and in step 2's aligned copy, and which
of them a 4-, 32- or 64-byte aligned load could read in place."""
from lab.base_model import BASE
from lab.export import order
from lab.gpt import GPT

model = GPT(BASE)
shapes = dict(model.state_dict())
for name, start in (("chapter 8's file", 30), ("step 2's copy", 32)):
    offsets, at = [], start
    for key in order(BASE):
        offsets.append(at)
        at += 4 * shapes[key].numel()
    counts = {a: sum(o % a == 0 for o in offsets) for a in (4, 32, 64)}
    print(f"{name:16}: {len(offsets)} arrays, the first at byte {offsets[0]}; aligned to 4: {counts[4]},"
          f" to 32: {counts[32]}, to 64: {counts[64]}")
