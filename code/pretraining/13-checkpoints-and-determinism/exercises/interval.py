"""Exercise: the cost of a lost cursor against how often the job restarts. s09's run of 1,000 updates, restarted
every 50, 200 or 500 updates without the stream's state; the held-out loss of each, and of the run that keeps it."""
from _step import run

ns = run("s09_effect.py", stop="val = {}")
full_loss, real_val, preempted = ns["full_loss"], ns["real_val"], ns["preempted"]
kept = full_loss(preempted(500, ("model", "optimizer", "step", "stream")), real_val)
print(f"stream state kept, restarts every 500: held-out {kept:.4f}")
for every in (500, 200, 50):
    lost = full_loss(preempted(every, ("model", "optimizer", "step")), real_val)
    print(f"stream state lost, restarts every {every:3d}: held-out {lost:.4f}, {lost - kept:+.4f}; "
          f"distinct windows {16 * every:,}")
