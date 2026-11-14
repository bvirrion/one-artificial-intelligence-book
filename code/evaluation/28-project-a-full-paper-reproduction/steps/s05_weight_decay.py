from grokking import DECAYS, first, run

print("weight decay  held-out 0.99 at step (seeds 0, 1, 2)  held-out accuracy at the end")
for w in DECAYS:
    logs = [run(decay=w, seed=s) for s in range(3)]
    steps = [first(log, "test") or "never" for log in logs]
    ends = [f"{log['test'][-1]:.2f}" for log in logs]
    print(f"{w:>12}  {str(steps):<35} {', '.join(ends)}")
