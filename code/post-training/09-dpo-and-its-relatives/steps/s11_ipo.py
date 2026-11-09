from lab.sft import cached

# DPO (beta 0.1) and IPO (tau 0.1, target gap 5) on ch. 7's 2000 pairs, seeds 1-3, 600 steps;
# cached.
print("loss  seed  gold   right  KL to ref  log-ratio rejected  at steps 100 / 600")
for loss in ("dpo", "ipo"):
    for s in (1, 2, 3):
        c = cached("lab.rl_llm:pocket_dpo", seed=s,
                   **({"loss": loss} if loss != "dpo" else {}))["curve"]
        a, b = c[2], c[-1]
        print(f"{loss:<4}  {s:4d}  {a['gold']:.2f}/{b['gold']:.2f}  "
              f"{a['task']:.2f}/{b['task']:.2f}"
              f"  {a['kl']:.2f}/{b['kl']:.2f}  "
              f"{a['rejected_logratio']:8.2f}/{b['rejected_logratio']:.2f}")
