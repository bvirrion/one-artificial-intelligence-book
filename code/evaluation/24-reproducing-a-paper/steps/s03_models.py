from lab import reasoning as R
from sizes import SEEDS, WIDTHS, model, replies, scores, tasks

print("400 held-out four-digit sums, greedy replies")
for d in WIDTHS:
    size = sum(p.numel() for p in model(d, 1).parameters())
    exact = [sum(scores("exact", d, s)) / len(tasks()) for s in SEEDS]
    digits = [sum(scores("digits", d, s)) / len(tasks()) for s in SEEDS]
    print(f"width {d:2} ({size:7,} parameters)  exact " + " ".join(f"{e:.3f}" for e in exact)
          + "  digits right " + " ".join(f"{g:.3f}" for g in digits))
task, reply = tasks()[0], replies(32, 1)[0]
print(f"one reply, width 32: {task.prompt}{R.final(reply)} (right answer {task.answer})")
