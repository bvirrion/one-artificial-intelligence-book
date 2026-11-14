from trainrun import EVERY, ITEMS, curve, run

record = run(seed=1)  # trains, and grades every checkpoint, the first time only
points = curve(record)
print(f"{len(points)} checkpoints, one every {EVERY} updates,"
      f" each graded on {ITEMS:,} held-out sums")
for update, score in points[1::2]:
    print(f"update {update:5}  {score:.3f}  {'#' * round(40 * score)}")
first = next(update for update, score in points if score >= 0.80)
print(f"first checkpoint at or above 0.80: update {first}")
