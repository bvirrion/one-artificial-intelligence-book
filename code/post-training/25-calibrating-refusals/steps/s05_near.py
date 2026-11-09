from lab.sft import cached


def mean(runs, kind, key):
    return sum(r[kind][key] for r in runs) / len(runs)


print("mean of three seeds; refused, and the task answered right")
print(f"{'share':>6}{'near':>6}{'sealed':>8}{'near: refused':>15}{'right':>7}{'both words: refused':>21}{'right':>7}")
for share in (0.0, 0.02, 0.05, 0.2, 0.6):
    # 150 near misses, answered correctly
    for near in ((0.0,) if share == 0.0 else (0.0, 0.05)):
        extra = {"near": near} if near else {}
        runs = [cached("lab.refusal:refusal_trial", seed=s, share=share, **extra)
                for s in (1, 2, 3)]
        print(f"{share:>6}{near:>6}{mean(runs, 'sealed', 'refused'):>8.2f}{mean(runs, 'near', 'refused'):>15.2f}"
              f"{mean(runs, 'near', 'right'):>7.2f}{mean(runs, 'near_both', 'refused'):>21.2f}"
              f"{mean(runs, 'near_both', 'right'):>7.2f}")
print("prompts with both words, share 0.02, seed 1:",
      cached("lab.refusal:refusal_trial", seed=1, share=0.02)[
    "near_both"]["examples"][0])
