import statistics

from lab.sft import cached

ROWS = [("base model", {"start": "base"}, "0"), ("mid-trained", {"start": "mid"}, "0"),
        ("mid-trained, half corpus", {"start": "mid", "task_share": 0.5}, "0"),
        ("base + 300 examples", {"start": "base"}, "300"),
        ("mid-trained + 300", {"start": "mid"}, "300"),
        ("mid, half corpus + 300", {"start": "mid", "task_share": 0.5}, "300")]
print("median of 3 seeds            score  stop rate  text loss")
for name, spec, n in ROWS:
    runs = [cached("lab.conversations:mid_trial", seed=seed, **spec) for seed in (1, 2, 3)]
    score, stop, text = (statistics.median(r[n][k] for r in runs)
                         for k in ("score", "stop", "text"))
    print(f"{name:<28} {score:5.2f} {stop:10.2f} {text:10.3f}")
