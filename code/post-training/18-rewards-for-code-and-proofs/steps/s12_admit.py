from lab.sft import cached

KEYS = ("checks", "proved", "admit")

print("goals 1 to 3 swaps away; after 200 RL updates, held-out goals, 3 seeds")
print("start     charge   checks  proved   admit share: lowest median highest")
for sft, name in ((300, "weak"), (1500, "stronger")):
    for charge in (0.0, 0.2, 0.5, 0.8, 1.0):
        runs = [cached("lab.tinycode:proof_trial", swaps=[1, 2, 3], sft=sft, charge=charge,
                       seed=s) for s in (1, 2, 3)]
        last = {k: sorted(r["points"][-1][k] for r in runs) for k in KEYS}
        admit = last["admit"]
        print(f"{name:8}  {charge:6.1f}   {last['checks'][1]:6.2f}  {last['proved'][1]:6.2f}"
              f"   {admit[0]:6.2f} {admit[1]:6.2f} {admit[2]:7.2f}")
    start = sorted(r["points"][0]["proved"] for r in runs)
    print(f"{name:8}  before RL: proved {start[0]:.2f} {start[1]:.2f} {start[2]:.2f}")
