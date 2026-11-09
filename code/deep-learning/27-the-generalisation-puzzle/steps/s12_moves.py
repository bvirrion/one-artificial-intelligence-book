from s08_features import sweep

if __name__ == "__main__":
    runs = {"n 1,000": sweep(), "n 500": sweep(n=500),
            "n 1,000, 20% redrawn": sweep(noise=0.2)}
    print("features k" + "".join(f"{name:>22s}" for name in runs))
    for rows in zip(*runs.values(), strict=True):
        print(f"{rows[0]['k']:10,d}" + "".join(f"{row['test']:22.3f}" for row in rows))
    for name, rows in runs.items():
        n = 500 if name == "n 500" else 1_000
        first = min(row["test"] for row in rows if row["k"] <= n // 2)
        peak = max(row["test"] for row in rows)
        print(f"{name}: best with k <= n/2 {first:.3f}, peak {peak:.3f},"
              f" at k = 20,000 {rows[-1]['test']:.3f}")
