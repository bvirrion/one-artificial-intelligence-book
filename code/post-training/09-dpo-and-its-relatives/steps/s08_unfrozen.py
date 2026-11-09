from lab.sft import cached

# The DPO run of s05 with one change inside lab.rl_llm.dpo_train: frozen=False, so the
# "reference" is the policy itself and the reference's log-probabilities are computed with
# gradients. Seed 2; cached.
for name, kw in (("frozen reference", {}), ("reference = policy", {"frozen": False})):
    print(name)
    print("  step   loss    gold   right  says Sure  log-ratio rejected")
    for row in cached("lab.rl_llm:pocket_dpo", seed=2, **kw)["curve"][::3]:
        loss = f"{row['loss']:.3f}" if row["loss"] is not None else "  -  "
        print(f"  {row['step']:4d}  {loss}  {row['gold']:5.2f}  {row['task']:5.2f}  "
              f"{row['sure']:9.2f}"
              f"  {row['rejected_logratio']:17.2f}")
