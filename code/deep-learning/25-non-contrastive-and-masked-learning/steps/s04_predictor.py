from s02_simsiam import trained

RUNS = {"with the stop-gradient": {}, "no predictor": {"predictor": False},
        "2,000 steps": {"steps": 2_000}}

if __name__ == "__main__":
    print("                          loss    spread   probe")
    for name, changes in RUNS.items():
        _, record = trained(**changes)
        loss = sum(record["losses"][-25:]) / 25
        spread, probe = record["spreads"][-1][1], record["probes"][-1][1]
        print(f"{name:25s} {loss:6.3f}   {spread:.4f}   {probe:.3f}")
