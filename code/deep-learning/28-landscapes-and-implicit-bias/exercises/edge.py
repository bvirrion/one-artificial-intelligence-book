"""Weekend problem: the edge of stability at four learning rates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_edge import edge  # noqa: E402

if __name__ == "__main__":
    print("lr    2/lr   top after step 1,000: low  high  above 2/lr   loss at 3,000  rises")
    for lr in (0.1, 0.2, 0.3, 0.4):
        losses, tops = edge(lr)
        late = [t for s, t in tops if s >= 1_000]
        above = sum(t > 2 / lr for t in late) / len(late)
        rises = sum(b > a for a, b in zip(losses, losses[1:], strict=False))
        print(f"{lr:3.1f}{2 / lr:7.2f}{min(late):26.2f}{max(late):6.2f}{above:11.2f}"
              f"{losses[-1]:16.4f}{rises:7d}")
