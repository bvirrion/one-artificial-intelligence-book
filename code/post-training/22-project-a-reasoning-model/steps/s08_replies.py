from lab.sft import cached

run = cached("lab.reasoner:project", seed=1)
for p in (run["points"][i] for i in (0, 2, 5, 15)):
    worked = p["right_worked"] / p["n_worked"]
    direct = p["right_direct"] / p["n_direct"]
    print(f"update {p['update']}: worked {p['n_worked']}/200, right {worked:.2f};"
          f" direct {p['n_direct']}/200, right {direct:.2f}")
    for text in p["replies"]:
        print("   ", text)
