from rollout import STAGES, stage

for w, share in STAGES:
    sent, rows, decision = stage(w, share)
    print(f"week {w}, {share:.0%} of the clients not held out: {len(sent)} messages from "
          f"{len({c for c, *_ in sent})} clients")
    for name, sense, bar, n, iv, word in rows:
        print(f"  {name:13} {sense} {bar:.2f}  n {n:4}  {iv.fmt():22} {word}")
    print(f"  gate: {decision}")
