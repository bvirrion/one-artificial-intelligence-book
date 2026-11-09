from lab.rl_infra import Config, run_system

HEAVY = {"name": "tinycode", "task": "dbl", "tests": list(range(-1500, 1500))}
RUNS = (("no cap", 0, 1000), ("cap 8", 8, 1000), ("cap 2", 2, 1000), ("cap 1", 1, 1000),
        ("stale <= 2", 0, 2), ("sync", 0, 0))

if __name__ == "__main__":
    print("run          wall s  queue max  stale mean  stale max  learner busy  score")
    for i, (name, cap, max_stale) in enumerate(RUNS):
        h = run_system(Config(env=HEAVY, policy="code", sft=400, updates=30, measure_every=30,
                              port=31030 + 10 * i, mode="async", max_stale=max_stale, cap=cap))
        print(f"{name:12} {h.wall:6.1f} {max(d[1] for d in h.depths):10}"
              f" {sum(h.stale) / len(h.stale):11.1f} {max(h.stale):10}"
              f" {h.busy['learner'] / h.wall:13.0%} {h.points[-1]['score']:6.2f}")
