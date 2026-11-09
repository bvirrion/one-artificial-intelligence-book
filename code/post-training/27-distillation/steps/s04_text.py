from lab.distill import flops_ratio
from lab.sft import cached

ref = cached("lab.distill:teacher_report")
print(f"val loss, nats per token: teacher BASE {ref['base']:.3f}, SMALL base model (5000 "
      f"steps) {ref['small']:.3f}")
print(f"one distillation step costs {flops_ratio():.2f} student steps, in parameter FLOPs")
print(f"{'student of SMALL shape':<34}{'seed 1':>8}{'seed 2':>8}{'seed 3':>8}")
for label, kw in (("alone, 1500 steps", {"mode": "alone"}),
                  ("soft only, T=2, 1500 steps", {"mode": "soft"}),
                  ("both, T=2, alpha=0.5, 1500 steps", {"mode": "both"}),
                  ("alone, 4252 steps (same FLOPs)", {"mode": "alone", "steps": 4252})):
    vals = [cached("lab.distill:text_trial", seed=s, **kw)["val"] for s in (1, 2, 3)]
    print(f"{label:<34}" + "".join(f"{v:>8.3f}" for v in vals))
