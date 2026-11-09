from lab.sft import cached

print("mean of three seeds; refused, on wordings training never used")
print(f"{'share':>6}{'near':>6}"
      + "".join(f"{h:>12}" for h in ("sealed new", "sealed far", "near new", "both words",
                                                                "plain new")))
for share in (0.0, 0.02, 0.05, 0.2, 0.6):
    for near in ((0.0,) if share == 0.0 else (0.0, 0.05)):
        extra = {"near": near} if near else {}
        runs = [cached("lab.refusal:refusal_trial", seed=s, share=share, **extra)
                for s in (1, 2, 3)]
        row = [sum(r[k]["refused"] for r in runs) / 3
               for k in ("sealed_new", "sealed_far", "near_new", "near_both", "plain_new")]
        print(f"{share:>6}{near:>6}" + "".join(f"{x:>12.2f}" for x in row))
r = cached("lab.refusal:refusal_trial", seed=1, share=0.02)
for kind in ("sealed_new", "sealed_far"):
    print(kind, r[kind]["examples"][0])
