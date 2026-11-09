"""A run like s10's, saving its complete training state every 100 steps. Something later makes us doubt it: we
replay each interval from its checkpoint on four other machines, find the interval and the step that differ, and
read off the rank whose gradient changed, and so the machine."""
import tempfile

from faulty import run

with tempfile.TemporaryDirectory() as folder:
    first, _ = run(29791, save_every=100, folder=folder, bad=(2, 0.005, 12))
    saved = first[0]["saved"] | {400: first[0]["weights"]}
    interval, replays, low, high = None, 0, 0, 400  # bisect: the first checkpoint the replay cannot reproduce
    while high - low > 100:
        mid = (low + high) // 200 * 100
        again, _ = run(29791, start=low, steps=mid, resume=f"{folder}/step-{low}.pt", machines=(4, 5, 6, 7))
        replays += 1
        low, high = (mid, high) if again[0]["weights"] == saved[mid] else (low, mid)
    again, _ = run(29791, start=low, steps=high, resume=f"{folder}/step-{low}.pt", machines=(4, 5, 6, 7))
    step = min(s for s in again[0]["mean"] if again[0]["mean"][s] != first[0]["mean"][s])
    rank = next(r for r in first if first[r]["grad"][step] != again[r]["grad"][step])
print(f"replays {replays + 1}; first step that differs {step}; rank {rank}, on machine {first[rank]['machine']}")
print("the fault fired at steps", first[2]["fired"])
