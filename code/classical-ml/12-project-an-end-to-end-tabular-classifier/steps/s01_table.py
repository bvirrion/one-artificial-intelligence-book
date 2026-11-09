import numpy as np
import pandas as pd


def campaign(n=40000, seed=0):
    """A generated phone campaign, in the order of the calls. Every defect in it is planted, and no person is real."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / n
    jobs = np.array(["admin", "blue", "tech", "services", "retired", "student"])
    job = rng.choice(jobs, n, p=[0.3, 0.25, 0.2, 0.15, 0.06, 0.04])
    late = (t > 0.8) & (rng.random(n) < 0.05)  # a category that only exists late in the file
    job = np.where(late, "gig", job)
    age = rng.integers(18, 85, n)
    balance = rng.lognormal(6, 1.2, n)
    contacts = rng.poisson(2, n)
    before = rng.random(n) < 0.15
    days = rng.integers(1, 30, n)
    pdays = np.where(before, days, 999)  # 999 stands for never contacted before: the sentinel of this table
    rate = 4.5 - 4.0 * t + rng.normal(0, 0.05, n)  # an interest rate: it falls through the file
    confidence = -45 + 12 * t + rng.normal(0, 0.5, n)
    base = np.where(t < 0.75, np.log(0.05 / 0.95), np.log(0.24 / 0.76))  # the base rate moves late in the file
    logit = (base + 0.25 * np.isin(job, ["retired", "student"]) + 0.012 * np.abs(age - 45)
             + 0.15 * (np.log(balance) - 6) - 0.2 * (contacts - 2) + before * (1.3 - 0.04 * days))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    duration = rng.lognormal(5 + 1.4 * y, 0.6)  # known once the call has ended, and planted as the leak
    return pd.DataFrame({"job": job, "age": age, "balance": balance, "contacts": contacts, "pdays": pdays,
                         "rate": rate, "confidence": confidence, "duration": duration, "y": y})


if __name__ == "__main__":
    table = campaign()
    print("rows", len(table), " columns", table.shape[1] - 1, f" share of yes {table['y'].mean():.3f}")
    print("yes by tenth of the file, in the order of the calls:")
    print(" ".join(f"{part.mean():.2f}" for part in np.array_split(table["y"].to_numpy(), 10)))
    print("sentinel: rows with pdays = 999:", int((table["pdays"] == 999).sum()))
