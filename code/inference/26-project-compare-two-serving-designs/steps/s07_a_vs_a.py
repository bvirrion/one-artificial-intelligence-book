"""Noise first: design A against itself, three pairs of fresh runs. No design differs here."""
import runpy

S = runpy.run_path("steps/s05_same_ports.py")
D = S["D"]
METRICS = ("goodput", "ttft50", "ttft99", "itl50", "compute")


def relative(pair):
    """The second run against the first, for each metric, as a fraction of the first."""
    first, second = pair
    return {m: second[m] / first[m] - 1 for m in METRICS}


if __name__ == "__main__":
    pairs = [[D["summary"](*S["run"]("A")) for _ in range(2)] for _ in range(3)]
    for k, pair in enumerate(pairs):
        for n, s in enumerate(pair):
            D["show"](f"pair {k + 1}{'ab'[n]}", s)
    diffs = [relative(p) for p in pairs]
    print("A against A, the second run of each pair against the first:")
    for m in METRICS:
        print(f"  {m:8} " + "  ".join(f"{d[m]:+6.1%}" for d in diffs)
              + f"   floor {max(abs(d[m]) for d in diffs):.1%}")
    D["save"]("s07_a_vs_a", pairs)
