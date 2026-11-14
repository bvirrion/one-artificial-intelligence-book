"""Where the strong student copies its weak supervisor's mistakes, and where it corrects them:
on the test images the supervisor gets wrong, how often the student gives the supervisor's
wrong answer, the true one, or a third; five seeds, 10 and 100 epochs. Under a minute."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from w2s import Y, split, student, weak  # noqa: E402

print("epochs   supervisor wrong   student copies it   student right   student other")
for epochs in (10, 100):
    copies = fixes = others = n = 0
    for seed in range(5):
        _, _, test = split(seed)
        labels, _, guess = weak(seed)
        mine, truth = student(seed, labels, epochs), Y[test]
        wrong = guess != truth
        n += wrong.sum()
        copies += (mine[wrong] == guess[wrong]).sum()
        fixes += (mine[wrong] == truth[wrong]).sum()
        others += ((mine[wrong] != guess[wrong]) & (mine[wrong] != truth[wrong])).sum()
    print(f"{epochs:6} {n:18} {copies / n:19.3f} {fixes / n:15.3f} {others / n:15.3f}")
