from lab.sft import cached

# lab.rl_llm.pocket_dpo: DPO, beta 0.1, 600 steps of 32 pairs, from ch. 6's supervised model of
# seed 2 on its 2000 rated pairs; cached. Evaluated every 50 steps on 300 fresh prompts, one
# sampled reply each.
curve = cached("lab.rl_llm:pocket_dpo", seed=2)["curve"]
print("step   loss    gold   right  says Sure  length  KL to ref  log-ratio rejected")
for row in curve[::2]:
    loss = f"{row['loss']:.3f}" if row["loss"] is not None else "  -  "
    print(f"{row['step']:4d}  {loss}  {row['gold']:5.2f}  {row['task']:5.2f}  "
          f"{row['sure']:9.2f}  {row['length']:6.2f}"
          f"  {row['kl']:9.3f}  {row['rejected_logratio']:17.2f}")
print("replies at the end:", curve[-1]["replies"])
