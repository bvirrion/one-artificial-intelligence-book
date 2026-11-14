"""Exercise 4: transcoders of 32 to 256 features (8 on) for the world model: how well each
rebuilds its layer, how many features never fire, and whether the replacement model still
answers the held-out two-hop questions."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.transcoder import replacement, transcoder_report  # noqa: E402
from world import world_model, world_transcoders  # noqa: E402

model, w = world_model()
held = [w.two(p) for p in w.people if p in w.held]
print("  m   FVU block 0   FVU block 1   dead 0   dead 1   held-out two-hop right")
for m in (32, 64, 128, 256):
    tcs = world_transcoders(m=m, k=8)
    r = transcoder_report(model, tcs, w.stream(seed=5))
    run = replacement(model, tcs)
    with torch.no_grad():
        right = sum(int(run(w.prompt(s))[0, -1].argmax().item() == w.tok.stoi[s.split()[-2]])
                    for s in held)
    print(f"{m:4d}  {r['fvu'][0]:11.4f}  {r['fvu'][1]:12.4f}  {r['dead'][0]:7.3f}  "
          f"{r['dead'][1]:7.3f}  {right:12d} of {len(held)}")
