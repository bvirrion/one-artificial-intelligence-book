import torch
from lab.assistant import assistant
from subspace import direction, pairs, patch_effect

model, tok = assistant("base")  # chapter 3's model and task
A, B, ra, rb = test = pairs("test")
with torch.no_grad():
    last = model(A)[:, -1]
    before = last.gather(1, rb[:, None])[:, 0] - last.gather(1, ra[:, None])[:, 0]
print(f"{len(A)} test pairs of an s-word and a c-word; unpatched, the other word's letter "
      f"trails by {-before.mean():.2f}")
for block in (0, 1):
    v = direction(block)  # one direction in 512 hidden units, fitted on 400 training pairs
    with torch.no_grad():
        gain = patch_effect(model, f"neurons.{block}", 13, v, test)
    print(f"patch along the direction in neurons.{block} at the last position: answer "
          f"swapped on {(gain > 0).float().mean():.2f} of pairs, mean {gain.mean():+.2f}")
