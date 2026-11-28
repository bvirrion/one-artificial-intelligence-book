"""Two other implementations of the same AdamW: foreach (one call per operation over all the
tensors) and fused (one kernel for the whole update), against the default loop over tensors.
First the way not to compare them: one run of the baseline, then one of foreach, five times."""
from acceptance import accept
from lab.timing import measure
from project import Setup

shots = []
for _ in range(5):
    before = measure(Setup().step, repeat=30, warmup=5).median
    after = measure(Setup(adamw={"foreach": True}).step, repeat=30, warmup=5).median
    shots.append(after / before)
print("one run each, five times, foreach / baseline: " + ", ".join(f"{r:.3f}" for r in shots))
accept("AdamW foreach", lambda: Setup(adamw={"foreach": True}))
accept("AdamW fused", lambda: Setup(adamw={"fused": True}))
