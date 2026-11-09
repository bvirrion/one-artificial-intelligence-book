from lab.scaling import GridPoint, run_data

LENGTHS = (2**18, 2**19, 2**20, 2**21, 2**22)
SHORT = (183_296, 367_616, 734_208, 1_468_416, 2_936_832)  # 0.7 of each length, in whole updates
print(f"{'tokens':>10s}{'clean':>8s}{'clean on 0.7 D':>16s}{'random 30%':>12s}{'spam 30%':>10s}"
      f"{'random - 0.7 D':>16s}{'spam - 0.7 D':>14s}")
for D, short in zip(LENGTHS, SHORT, strict=True):
    clean, budget = (run_data(GridPoint.tier("G3", t), {})["held_out"] for t in (D, short))
    rand, spam = (run_data(GridPoint.tier("G3", D), {"junk": k, "share": 0.3})["held_out"]
                  for k in ("random", "spam"))
    print(f"{D:10,}{clean:8.4f}{budget:16.4f}{rand:12.4f}{spam:10.4f}{rand - budget:+16.4f}{spam - budget:+14.4f}")
