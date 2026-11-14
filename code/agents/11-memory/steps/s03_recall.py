from lab.memory import ASK
from year import replay, score

for half_life in (None, 30):
    fixed, moved, n_fixed, n_moved = score(replay(half_life=half_life)[1])
    print("similarity" if half_life is None else f"+ recency, half-life {half_life}")
    print(f"  right on {n_fixed} facts never changed {fixed:.3f},"
          f" on {n_moved} changed {moved:.3f}")
    store, _ = replay(half_life=half_life, until=134)  # the year to 14 May
    for m in store.recall("Maren Lonie", ASK["city"], now=133, half_life=half_life):
        print(f"  day {m.day:3}  {m.text}")
