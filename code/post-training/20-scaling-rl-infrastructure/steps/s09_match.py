from lab.rl_infra import Config, match, run_system

if __name__ == "__main__":  # the workers import this file: run only in the learner
    sids = [7000, 7001, 7002]
    pairs = [(7002, 1.0), (7000, 0.0), (7001, 0.0)]  # graded out of order: the shortest first
    print("samples", sids, "grades", pairs)
    print("by position:", match(sids, pairs, "position"), " by id:", match(sids, pairs, "id"))
    print("seed  start   after 100 updates: by id  by position")
    for seed in (1, 2, 3):
        scores = {}
        for i, how in enumerate(("id", "position")):
            h = run_system(Config(seed=seed, updates=100, measure_every=100, match=how,
                                  port=31300 + 10 * (2 * seed + i)))
            scores[how] = h.points
        print(f"{seed:4} {scores['id'][0]['score']:6.2f} {scores['id'][-1]['score']:22.2f}"
              f" {scores['position'][-1]['score']:12.2f}")
