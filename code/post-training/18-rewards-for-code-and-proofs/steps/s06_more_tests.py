from lab.sft import cached

TESTS = [[2], [2, -3], [2, -3, 5], [2, -3, 5, -8, 7]]
print("tests  reward  hidden pass rate   half correct from update   greedy kinds")
for tests in TESTS:
    runs = [cached("lab.tinycode:code_trial", visible=tests, seed=s) for s in (1, 2, 3)]
    reward = sorted(r["points"][-1]["visible"] for r in runs)
    hidden = sorted(r["points"][-1]["hidden"] for r in runs)
    first = [next((w["update"] for w in r["rows"] if w["correct"] >= 0.5), None) for r in runs]
    kinds = [r["points"][-1]["greedy_kind"] for r in runs]
    print(f"{len(tests):5}  {reward[1]:6.2f}  {hidden[0]:.2f} {hidden[1]:.2f} {hidden[2]:.2f}"
          f"     {str(first):24}   {' '.join(kinds)}")
