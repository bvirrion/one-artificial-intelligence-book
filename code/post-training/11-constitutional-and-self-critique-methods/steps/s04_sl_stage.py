from lab.sft import cached

# Constitutional AI's first stage, one pass, seeds 1-3: 2000 drafts of the supervised policy,
# critiqued by the learned critic, revised by the fallible reviser; then 500 steps of
# fine-tuning on the revisions. Gold of the drafts and the revisions, then the policy before
# and after, on 300 fresh prompts.
print("seed  drafts  revisions   policy: gold  right  brief  period  ->  gold  right  brief  "
      "period")
for s in (1, 2, 3):
    r = cached("lab.principles:cai_trial", seed=s)
    b, a = r["base"], r["sl"]
    print(f"{s:4d}  {r['drafts_gold']:6.3f}  {r['revisions_gold']:9.3f}" + "          "
          + "  ".join(f"{b[k]:5.2f}" for k in ("gold", "right", "brief", "period")) + "  ->  "
          + "  ".join(f"{a[k]:5.2f}" for k in ("gold", "right", "brief", "period")))
