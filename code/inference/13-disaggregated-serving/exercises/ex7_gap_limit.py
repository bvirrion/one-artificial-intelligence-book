"""Exercise 7: the pause limit decides the comparison. Goodput of four GPUs co-located and split at 200 Gb/s, with
the longest pause allowed at 100, 200 and 400 ms and with no pause limit, against the prompt's length."""
from _sim import simulator

print("pause limit  prompt  co-located  split at 200 Gb/s  (requests/s)")
for gap in (0.1, 0.2, 0.4, float("inf")):
    sim = simulator()
    sim["GAP_SLO"] = gap  # met() reads it from its namespace
    for prompt in (512, 1024, 2048, 4096):
        co = sim["goodput"](lambda t, s=sim: s["colocated"](t, 4), prompt)
        split, p = sim["best_split"](prompt, 200e9 / 8)
        label = "none" if gap == float("inf") else f"{1000 * gap:.0f} ms"
        print(f"{label:>11} {prompt:7} {co:11.1f} {split:13.1f} ({p}+{4 - p})")
