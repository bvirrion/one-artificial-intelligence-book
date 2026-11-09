from lab.rl_infra import Config, run_system


def report(h):
    print(f"{h.updates} updates in {h.wall:.1f} s; score "
          + " -> ".join(f"{p['score']:.2f}" for p in h.points))
    print("process   busy share of the run")
    for name in ("sampler", "grader", "learner"):
        print(f"{name:9} {h.busy.get(name, 0.0) / h.wall:10.0%}")


if __name__ == "__main__":
    report(run_system(Config(env={"name": "add"}, updates=60, measure_every=30, port=31000)))
