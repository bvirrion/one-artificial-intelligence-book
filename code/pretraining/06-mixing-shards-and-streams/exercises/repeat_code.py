"""Exercise 7: code read for many epochs. Its training loss on the windows read, its held-out loss, and the epochs of
code so far, every 200 steps, at weights 0.4 and 0.8."""
import numpy as np
import torch
from _step import run

ns = run("s13_online.py", stop="print(f\"{'mix'")
T, STEPS, OnlineMix, train, sizes = ns["T"], ns["STEPS"], ns["OnlineMix"], ns["train"], ns["sizes"]
books = sum(n for d, n in sizes.items() if d != "code")
CODE_WINDOWS = sum(len(range(0, s["tokens"] - T - 1, T)) for s in ns["shards"] if s["domain"] == "code")
for code in (0.4, 0.8):
    weights = {d: (1 - code) * n / books for d, n in sizes.items() if d != "code"} | {"code": code}
    mix = OnlineMix(weights, 0, warmup=STEPS + 1)  # a fixed mixture: the policy never moves
    k, seen = mix.names.index("code"), []  # (step, loss) of every code window read

    def observe(step, per_window, mix=mix, k=k, seen=seen):
        mix.observe(step, per_window)
        seen.extend((step, v) for v in per_window[torch.from_numpy(mix.picked == k)].tolist())

    _, curve = train(mix.next_batch, every=200, observe=observe)
    print(f"code weight {code}, {CODE_WINDOWS:,} windows an epoch: step, code epochs read,"
          " code training loss (last 200 steps), held-out code loss")
    for step, losses in curve:
        recent = [v for s, v in seen if step - 200 <= s < step]
        read = sum(s < step for s, _ in seen)
        print(f"{step:6d}{read / CODE_WINDOWS:8.2f}{np.mean(recent):10.3f}{losses['code']:10.3f}")
