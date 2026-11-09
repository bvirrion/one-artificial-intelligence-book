from lab.sft import cached

print("learning rate  held-out text loss before -> after   task score (seen words)")
for lr in (3e-4, 1e-3, 3e-3):
    r = cached("lab.sft:sft_trial", start="small", n=3000, seed=1, lr=lr, corpus_loss=True)
    print(f"{lr:>13g}  {r['before']:.3f} -> {r['after']:.3f}{'':>19}{r['seen']['score']:.2f}")
