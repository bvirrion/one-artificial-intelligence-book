"""What a bug costs when it is found late: every stage from the one that made it to the one that found it reruns."""
STAGES = ["fetch", "extract", "filter", "dedup", "tokenise", "shard", "train", "evaluate", "save"]
SECONDS = [0.15, 0.15, 0.25, 0.01, 1.02, 0.14, 44.30, 6.81, 0.00]  # one laptop run (s11)

print("made at    found at the same stage   found at evaluate   multiplier")
for i in range(6):
    now = SECONDS[i]
    late = sum(SECONDS[i : STAGES.index("evaluate") + 1])
    multiplier = f"{late / now:,.0f}" if now >= 0.1 else "-"  # a stage this short is all noise
    print(f"{STAGES[i]:<10} {now:13.2f} s {late:22.2f} s {multiplier:>12}")
