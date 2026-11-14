from criteria import evaluate, judge
from traffic import week

shadow = week(1)  # a week of traffic, every message answered by the system and not sent
print(f"shadow pilot: {len(shadow)} messages from {len({c for c, *_ in shadow})} clients")
for name, sense, bar, n, iv, word in judge(evaluate([m[1:] for m in shadow], 2)):
    print(f"  {name:13} {sense} {bar:.2f}  n {n:4}  {iv.fmt():22} {word}")
