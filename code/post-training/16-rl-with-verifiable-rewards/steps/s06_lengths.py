from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


for digits, sft in ((3, 1500), (4, 2000)):
    runs = [cached("lab.reasoning:rlvr_trial", digits=digits, sft=sft, seed=s)["points"]
            for s in (1, 2, 3)]  # 200 updates each, measured every 10 on 400 held-out sums
    print(f"{digits} digits, seed of {sft} SFT updates; lowest, median, highest of 3 seeds")
    for u in (0, 50, 100, 200):
        at = [next(p for p in run if p["update"] == u) for run in runs]
        print(f"   update {u:3d}: sampled {spread(p['sampled'] for p in at)},"
              f" greedy {spread(p['greedy'] for p in at)},"
              f" worked share {spread(p['share'] for p in at)}")
