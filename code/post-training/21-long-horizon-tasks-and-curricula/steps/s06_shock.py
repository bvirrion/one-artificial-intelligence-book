from lab.sft import cached

out = cached("lab.curricula:switch", seed=1)
print("update  stage   2 digits: right  steps written      3 digits: right  steps written")
for row in out["rows"]:
    cells = []
    for k in ("2", "3"):
        steps = row[k]["steps"]
        mode = max(set(steps), key=steps.count)
        share = steps.count(mode) / len(steps)
        cells.append(f"{row[k]['right']:6.2f}   {share:4.0%} write {mode}")
    print(f"{row['update']:6} {row['stage']:6} {cells[0]:>25} {cells[1]:>32}")
for row in out["rows"][:3]:
    print(f"update {row['update']}, a 2-digit sum: {row['2']['example'][:64]}")
