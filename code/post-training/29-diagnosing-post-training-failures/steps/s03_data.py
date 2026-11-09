from lab.sft import cached

RUNS = ("healthy", "D1", "D2", "D3")  # the data faults beside the healthy run
table = cached("lab.fault_bench:probe_table", seed=1)
print(f"{'run':<9}{'SFT loss':>10}{'RM loss':>15}{'RM held':>9}{'reward':>15}{'KL':>6}"
      f"{'score':>8}{'right':>7}{'malf.':>7}{'green':>7}")
for name in RUNS:
    d = table[name]["dashboard"]
    rm, loop = d["rm_loss"], d["loop"]
    green = d["sft_loss"][1] < d["sft_loss"][0] and rm[-1] < rm[0] and loop[-1][1] > loop[0][1]
    print(f"{name:<9}{d['sft_loss'][0]:>5.2f}>{d['sft_loss'][1]:.2f}{rm[0]:>9.3f}>{rm[-1]:.3f}"
          f"{d['rm_held_accuracy']:>9.3f}{loop[0][1]:>8.2f}>{loop[-1][1]:.2f}{loop[-1][2]:>7.2f}"
          f"{d['score']:>8.3f}{d['right']:>7.2f}{d['malformed']:>7.2f}{'yes' if green else 'no':>7}")
