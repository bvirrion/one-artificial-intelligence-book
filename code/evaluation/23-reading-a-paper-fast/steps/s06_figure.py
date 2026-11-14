from paper import FIGURE, TABLE
from paperchecks import looks

_, _, base, _, ours, _ = TABLE[FIGURE["task"]]
floor = FIGURE["axis from"]
cut, full = looks(base, ours, floor), looks(base, ours, 0)
task = FIGURE["task"]
print(f"{task}: baseline {base:.2f}, ours {ours:.2f}, gain {ours - base:.2f} points")
print(f"bars on an axis from {floor}: ours looks {cut:.2f} times as tall")
print(f"bars on an axis from 0: ours looks {full:.3f} times as tall")
print(f"as error rates: {100 - base:.2f}% against {100 - ours:.2f}%, "
      f"{(100 - base) / (100 - ours):.2f} times fewer errors")
