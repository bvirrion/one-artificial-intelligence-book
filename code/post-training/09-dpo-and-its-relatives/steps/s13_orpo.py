from statistics import median

from lab.pocket import sft_model
from lab.sft import cached

# ORPO: no reference model, the supervised loss on the chosen reply plus lam times the
# odds-ratio loss. Seeds 1-3.
print("method  models held  parameters held  gold at 600 (seeds 1, 2, 3)   median  says Sure "
      "(median)")
n = sum(p.numel() for p in sft_model(seed=2).parameters())
for loss, held in (("dpo", 2), ("orpo", 1)):
    ends = [cached("lab.rl_llm:pocket_dpo", seed=s,
                   **({"loss": loss} if loss != "dpo" else {}))["curve"][-1]
            for s in (1, 2, 3)]
    gold = [e["gold"] for e in ends]
    print(f"{loss:<6}  {held:11d}  {held * n:15d}  " + "  ".join(f"{g:5.2f}" for g in gold)
          + f"            {median(gold):6.2f}  {median(e['sure'] for e in ends):.2f}")
