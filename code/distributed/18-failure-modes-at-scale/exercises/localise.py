"""Exercise 7: the mutant. A wait metric averaged over the ranks is one number per run: it says that something is
slow, never which rank. Per-rank waits from chapter 18's s02 shape, with the slow rank planted in turn."""
import statistics


def logs_with(slow, base=5.5, comm=1.0, extra=1.6):
    compute = [base + (extra if r == slow else 0.0) for r in range(4)]
    done = max(compute) + comm
    return {r: {"wait": [done - c]} for r, c in enumerate(compute)}


for slow in range(4):
    logs = logs_with(slow)
    per_rank = {r: statistics.median(log["wait"]) for r, log in logs.items()}
    mean = statistics.mean(per_rank.values())
    print(f"planted {slow}: least wait at rank {min(per_rank, key=per_rank.get)}; mean wait {mean:.2f} ms")
