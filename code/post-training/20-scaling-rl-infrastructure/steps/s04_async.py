from lab.rl_infra import Config, run_system

HEAVY = {"name": "tinycode", "task": "dbl", "tests": list(range(-1500, 1500))}


def report(h):
    print(f"{h.updates} updates in {h.wall:.1f} s; score "
          + " -> ".join(f"{p['score']:.2f}" for p in h.points))
    print("process   busy share of the run")
    for name in ("sampler", "grader", "learner"):
        print(f"{name:9} {h.busy.get(name, 0.0) / h.wall:10.0%}")
    print(f"staleness in updates: mean {sum(h.stale) / len(h.stale):.1f}, max {max(h.stale)}")
    print("second   batches waiting for the grader")
    for i in range(6):
        at, grader_queue, _ = next(d for d in h.depths if d[0] >= i / 5 * h.depths[-1][0])
        print(f"{at:6.1f} {grader_queue:10}")


if __name__ == "__main__":
    report(run_system(Config(env=HEAVY, policy="code", sft=400, updates=30, measure_every=30,
                             port=31020, mode="async", max_stale=1000)))
