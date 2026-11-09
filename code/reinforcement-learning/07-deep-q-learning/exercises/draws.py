"""How often is one stored move used? Batch 64, every second move, capacity 20000."""
import numpy as np
from lab.rl_replay import ReplayBuffer

MOVES = 15000
buffer = ReplayBuffer(20000, (1,), (), seed=0)
counts = np.zeros(MOVES)
for t in range(1, MOVES + 1):
    buffer.add(np.array([t - 1.0]), 0, 0.0, np.zeros(1), False)
    if t % 2 == 0 and buffer.size >= 64:
        drawn, *_ = buffer.sample(64)
        np.add.at(counts, drawn[:, 0].astype(int), 1)


def expected(born):
    """The sum over later even moves t >= 64 of 64 / t."""
    return sum(64 / t for t in range(max(born, 64) + (max(born, 64) % 2), MOVES + 1, 2))


for born in (1, 1000, 5000, 10000, 14000):
    print(f"move {born:5d}: expected {expected(born):6.2f}, drawn {counts[born - 1]:.0f}")
print(f"total draws {counts.sum():.0f}, mean per move {counts.mean():.2f}")
