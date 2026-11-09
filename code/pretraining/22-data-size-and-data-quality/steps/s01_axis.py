from lab.scaling import GridPoint, run_data

G3 = GridPoint.tier("G3", 2**20)  # 1,048,576 tokens seen in every run below; only the training set changes
print(f"{'unique tokens':>14s}{'passes':>9s}{'held-out':>10s}{'train':>8s}{'gap':>8s}")
for unique in (2**15, 2**16, 2**17, 2**18, 2**19, 2**20, None):
    r = run_data(G3, {"unique": unique})
    U = r["data"]["kept clean"]  # None: the whole train split, 3,710,719 tokens
    print(f"{U:14,}{G3.tokens / U:9.2f}{r['held_out']:10.4f}{r['train']:8.4f}{r['held_out'] - r['train']:8.4f}")
