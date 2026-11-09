import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, run  # noqa: E402

dense, plain = run(1, ff_mult=4), run(1, **{**MOE, "aux_coef": 0.0})  # no balancing
print(f"validation loss: dense {dense['val']:.3f}, 16 experts, top-2 {plain['val']:.3f}")
for layer in (0, 1):
    print(f"layer {layer + 1}: share of routed slots per expert, %, largest first")
    for step in (0, 100, 500, 1499):
        shares = sorted(plain["load"][plain["steps"].index(step)][layer], reverse=True)
        idle = sum(s < 0.01 for s in shares)
        row = " ".join(f"{100 * s:3.0f}" for s in shares)
        print(f"  step {step:4d}: {row}   under 1%: {idle:2d}")
