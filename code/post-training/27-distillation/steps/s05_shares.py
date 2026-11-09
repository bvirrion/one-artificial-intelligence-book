from lab.sft import cached

print("val loss after 1500 steps, mean of three seeds (lowest-highest)")
print(f"{'share of corpus':<16}{'tokens':>10}{'alone':>21}{'soft only':>21}{'both':>21}")
for share in (0.05, 0.2, 1.0):
    extra = {"share": share} if share < 1 else {}
    row = []
    for mode in ("alone", "soft", "both"):
        vals = [cached("lab.distill:text_trial", seed=s, mode=mode, **extra)["val"]
                for s in (1, 2, 3)]
        row.append(f"{sum(vals) / 3:.3f} ({min(vals):.3f}-{max(vals):.3f})")
    tokens = cached("lab.distill:text_trial", seed=1, mode="alone", **extra)["train_tokens"]
    print(f"{share:<16}{tokens:>10,}" + "".join(f"{r:>21}" for r in row))
