import math

from s05_change import WIDTHS, table

if __name__ == "__main__":
    rows = table("circle")
    a, b = WIDTHS.index(256), WIDTHS.index(1_024)
    slope = math.log(rows[b][0] / rows[a][0]) / math.log(4)
    print(f"one seed, widths 256 and 1,024: the change scales as width^{slope:.2f}")
    for name in ("circle", "digits"):
        rows = table(name)
        pairs = [math.log(rows[i + 1][s] / rows[i][s]) / math.log(4)
                 for i in range(len(WIDTHS) - 1) for s in range(3)]
        print(f"{name}: the same slope over every seed and pair of neighbouring widths: "
              f"{min(pairs):+.2f} to {max(pairs):+.2f}")
