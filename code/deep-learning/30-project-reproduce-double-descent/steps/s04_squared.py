import statistics

from s03_network import params, run

WIDTHS = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 400)


def sweep(seeds=range(5), at=6_000, widths=WIDTHS, **config):
    """Each width's rows at step `at`, one per seed; squared error unless told otherwise."""
    config.setdefault("kind", "mse")
    return {w: [run(w, seed=s, **config)[at] for s in seeds] for w in widths}


def mean_sd(rows, key):
    values = [r[key] for r in rows]
    return statistics.mean(values), statistics.stdev(values)


if __name__ == "__main__":
    print("mean of 5 seeds after 6,000 steps, and the sd of their test errors")
    print("width   parameters   train error   train loss   test error     sd   test loss")
    for w, rows in sweep().items():
        train, train_loss = mean_sd(rows, "train_error")[0], mean_sd(rows, "train_loss")[0]
        (error, spread), loss = mean_sd(rows, "test_error"), mean_sd(rows, "test_loss")[0]
        print(f"{w:5d}{params(w):13,d}{train:14.3f}{train_loss:13.4f}"
              f"{error:13.3f}{spread:7.3f}{loss:12.3f}")
