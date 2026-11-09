"""Exercise 4: one poisoned batch every 1,000, 200 and 50 updates: what it costs the held-out loss."""
from _step import run

ns = run("s02_poison.py", stop="log = run_broken")
for every in (1000, 200, 50):
    def poison(step, x, y, every=every):
        torch = ns["torch"]
        if step % every == every - 1:
            return torch.full_like(x, ns["POISON"]), torch.full_like(y, ns["POISON"])
        return x, y
    log = ns["run_broken"](f"poison_every_{every}", ns["Fault"](batch=poison))
    print(f"a poisoned batch every {every:4d} updates: held-out at 1000 {log['val'][-1]:.3f}")
