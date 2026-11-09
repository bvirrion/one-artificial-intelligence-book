from lab.sft import cached

print("two-step goals; supervised 300 updates, a tenth of its proofs ending in an admit;")
print("RL with the checker's reward, an admit free; 128 sampled proofs of held-out goals")
print("seed  update  checks  admit  proved")
for seed in (1, 2, 3):
    r = cached("lab.tinycode:proof_trial", seed=seed)
    for p in (r["points"][0], r["points"][5], r["points"][-1]):
        shares = f"{p['checks']:6.2f}  {p['admit']:5.2f}  {p['proved']:6.2f}"
        print(f"{seed:4}  {p['update']:6}  {shares}")
