from lab.sft import cached
from s05_loop import spread

MATCHED = {"sft": 3000, "lr": 3e-4}  # a longer seed and a larger step, as in chapter 16
starts = {"BASE": {}, "random weights": {"start": "random"},
          "BASE, longer seed": MATCHED, "random, longer seed": {"start": "random", **MATCHED}}

if __name__ == "__main__":
    print("2 digits; lowest, median, highest of 3 seeds")
    for name, kw in starts.items():
        runs = [cached("lab.reasoner:project", seed=s, **kw) for s in (1, 2, 3)]
        loss = spread(r["sft_loss"][0] for r in runs), spread(r["sft_loss"][-1] for r in runs)
        print(f"{name}: SFT loss, first 100 steps {loss[0]}, last 100 {loss[1]}")
        for u in (0, 50, 150):
            at = [r["points"][u // 10] for r in runs]
            print(f"   update {u:3d}: sampled {spread(p['sampled'] for p in at)},"
                  f" worked share {spread(p['share'] for p in at)}")
