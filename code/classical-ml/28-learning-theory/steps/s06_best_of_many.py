import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rules, m, delta, runs = 1000, 100, 0.05, 2000
    one = np.sqrt(np.log(2 / delta) / (2 * m))  # Hoeffding for one rule fixed in advance
    many = np.sqrt(np.log(2 * rules / delta) / (2 * m))  # the same, with the union over all 1000
    held_one = held_many = 0
    for _ in range(runs):
        # 1000 rules that guess: on any fresh example each is right with probability exactly one half
        wrong = rng.random((rules, m)) < 0.5
        best = wrong.mean(1).min()  # the rule with the lowest training error, chosen after looking
        held_one += 0.5 <= best + one
        held_many += 0.5 <= best + many
    print(f"best training error, last run: {best:.2f}; every rule's true error: 0.50")
    print(f"bound for one rule, +{one:.3f}: holds in {held_one / runs:.3f} of runs (promised {1 - delta})")
    print(f"bound with ln(2|H|/delta), +{many:.3f}: holds in {held_many / runs:.3f} of runs")
