"""Write the chart data: the mutants each test family catches, read from the captured outputs of s03 (the suite) and
s04 (the property); and the chance of a false red against the number of tests, from the formula 1 - (1 - p)^n."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
FAMILIES = [("shape", "test_shape"), ("first loss", "test_first_loss"), ("causal", "test_causal"),
            ("overfit one batch", "test_overfits_batch"), ("shifted targets", "test_shifted"),
            ("differential", "test_attention_matches_reference")]


def kills():
    suite = (HERE / "outputs" / "s03_invariants.txt").read_text().splitlines()[1:-1]
    rows = [(label, sum(name in line.split("caught by ")[-1].split(", ") for line in suite if "caught by" in line))
            for label, name in FAMILIES]
    prop = (HERE / "outputs" / "s04_properties.txt").read_text().splitlines()[2:]
    return rows + [("property (40 sizes)", sum(" fails at " in line for line in prop))]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "kills.csv", "w") as f:
        f.write("family,caught\n")
        for label, n in kills():
            f.write(f"{label},{n}\n")
    with open(OUT / "false_red.csv", "w") as f:
        f.write("n,p1e-4,p1e-3,p1e-2\n")
        for n in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]:
            f.write(f"{n}," + ",".join(f"{1 - (1 - p) ** n:.6f}" for p in (1e-4, 1e-3, 1e-2)) + "\n")
    print("wrote", OUT)
