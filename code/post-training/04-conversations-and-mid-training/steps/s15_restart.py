from lab.sft import cached

RUNS = [("anneal from 2e-4", {"start": "mid", "task_share": 0.5, "seed": 1}),
        ("restart at 2e-3", {"start": "mid", "task_share": 0.5, "restart": True, "seed": 1})]
print("half corpus text; mean loss of the 100 steps up to step 300, 600, 900, 1200, 1500; "
      "base model text: 2.872")
for name, spec in RUNS:
    r = cached("lab.conversations:mid_trial", **spec)
    curve = " ".join(f"{v:.2f}" for v in r["mid_loss"][2::3])
    print(f"{name:<17} {curve}   text {r['after_mid']:.3f}   score after 300 examples "
          f"{r['300']['score']:.2f}")
