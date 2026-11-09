from lab.sft import cached

runs = [cached("lab.tinycode:code_trial", visible=[2], seed=seed) for seed in (1, 2, 3)]
print("64 sampled programs: share of the reward's test passed / of the 20 hidden tests passed")
print("update      seed 1        seed 2        seed 3")
for i in range(0, 21, 4):
    cells = [f"{r['points'][i]['visible']:.2f} / {r['points'][i]['hidden']:.2f}" for r in runs]
    print(f"{runs[0]['points'][i]['update']:6}   " + "   ".join(cells))
