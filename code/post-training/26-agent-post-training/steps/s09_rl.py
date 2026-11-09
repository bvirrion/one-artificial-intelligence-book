from lab.sft import cached

# RL on outcomes from a run whose episodes call the calculator on half the small sums: reward 1
# for a right answer, less a price per call; 300 updates of 16 tasks with four episodes each.
# The share of tasks with a call, sampled during training and greedy on 600 held-out tasks
# after it, and the direct accuracy on small sums, at five prices.


def row(label, r):
    small, sums = [c["small_called"] for c in r["curve"]], r["after"]["sum"]
    print(f"{label:<14}{small[0]:>8.2f}{small[-1]:>7.2f}{r['after']['small']['called']:>9.2f}"
          f"{r['direct_after']['small']:>9.2f}{sums['called']:>14.2f}{sums['right']:>7.2f}")


print("              small sums: sampled calls, greedy, direct    three-digit sums")
print("price            first   last    after    after        called  right")
for cost in (0.0, 0.2, 0.4, 0.6, 0.8):
    row(f"{cost:.1f}", cached("lab.tool_env:rl_trial", cost=cost))
# the mutant: each message capped
row("cut at 12 ids", cached("lab.tool_env:rl_trial", cost=0.2, max_new=12))
