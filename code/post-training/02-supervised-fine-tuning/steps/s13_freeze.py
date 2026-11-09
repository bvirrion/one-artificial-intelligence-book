from lab.sft import cached

print("trained                        held-out text loss after   task score (seen words)")
runs = [("everything", {"lr": 1e-3}), ("block 2 and head", {"freeze": 1}),
        ("head and final norm", {"freeze": 2})]
for name, change in runs:
    r = cached("lab.sft:sft_trial", start="small", n=3000, seed=1, corpus_loss=True, **change)
    print(f"{name:<30} {r['after']:.3f}{'':>22}{r['seen']['score']:.2f}")
