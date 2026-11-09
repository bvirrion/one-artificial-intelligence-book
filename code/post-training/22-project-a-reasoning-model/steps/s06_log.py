from lab.sft import cached

run = cached("lab.reasoner:project", seed=1)
print("update  sampled  greedy  share  length  reward  zero-adv  grad norm")
for p in run["points"]:
    log = (f"  {p['reward']:.2f}      {p['zero_adv']:.2f}       {p['grad_norm']:.1f}"
           if "reward" in p else "")
    print(f"  {p['update']:4d}     {p['sampled']:.2f}    {p['greedy']:.2f}   {p['share']:.2f}"
          f"    {p['length']:4.1f}{log}")
first = next(p for p in run["points"] if p["greedy"] >= 0.95)
print(f"a greedy-only bar of 0.95 passes at update {first['update']},"
      f" where the sampled score is {first['sampled']:.2f}")
