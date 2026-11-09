from s02_simsiam import trained

if __name__ == "__main__":
    print("  tau    loss    spread   probe")
    for tau in (0.0, 0.9, 0.99, 0.999, 1.0):
        _, record = trained(trainer="s05_momentum:byol", tau=tau)
        loss = sum(record["losses"][-25:]) / 25
        spread, probe = record["spreads"][-1][1], record["probes"][-1][1]
        print(f"{tau:5}  {loss:6.3f}   {spread:.4f}   {probe:.3f}")
