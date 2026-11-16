"""The task and its acceptance test: 100 fixed starts, the block within 2 cm of the mark
after 10 s, reported with a 95 % interval."""
import cell
import numpy as np
from acceptance import wilson

starts = [cell.Start(s) for s in cell.STARTS]
gaps = np.array([s.mark - s.block for s in starts])
print(f"{len(starts)} starts: block from {min(s.block for s in starts):.2f} to "
      f"{max(s.block for s in starts):.2f} m, mark {min(s.mark for s in starts):.2f} to "
      f"{max(s.mark for s in starts):.2f} m")
print(f"pushes to the left: {np.sum(gaps < 0)}; distance to push: median "
      f"{np.median(np.abs(gaps)) * 100:.0f} cm, from {np.abs(gaps).min() * 100:.0f} to "
      f"{np.abs(gaps).max() * 100:.0f} cm")
hand_over = sum(abs(s.hand[0] - s.block) < cell.Cell(s).scene.size / 2 for s in starts)
print(f"no start is a success already; the hand starts above the block in {hand_over}")
for k in (50, 90, 100):
    lo, hi = wilson(k, 100)
    print(f"{k} of 100 would be reported as {lo:.0%} to {hi:.0%}")
