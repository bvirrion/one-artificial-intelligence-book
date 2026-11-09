from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


if __name__ == "__main__":
    runs = [cached("lab.reasoner:project", seed=s)["points"] for s in (1, 2, 3)]
    print("2 digits, 150 updates of 8 sums x 8 samples; lowest, median, highest of 3 seeds")
    for u in (0, 50, 100, 150):
        at = [run[u // 10] for run in runs]
        print(f"   update {u:3d}: sampled {spread(p['sampled'] for p in at)},"
              f" greedy {spread(p['greedy'] for p in at)},"
              f" worked share {spread(p['share'] for p in at)}")
