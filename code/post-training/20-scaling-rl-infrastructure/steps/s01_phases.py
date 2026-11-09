from statistics import median

from lab.rl_infra import time_phases

TASKS = (("sums", {"name": "add"}, "add", 900),
         ("programs, 5 tests", {"name": "tinycode", "task": "dbl"}, "code", 400),
         ("programs, 3000 tests", {"name": "tinycode", "task": "dbl",
                                   "tests": list(range(-1500, 1500))}, "code", 400))
print("seconds per update, median of 20 updates, on this laptop")
print("task                  sample   grade   learn")
for name, env, policy, sft in TASKS:
    t = time_phases(env, policy, sft, updates=20)
    m = {phase: median(times) for phase, times in t.items()}
    total = sum(m.values())
    print(f"{name:20} {m['sample']:7.3f} {m['grade']:7.3f} {m['learn']:7.3f}   "
          f"slowest: {max(m, key=m.get)} ({max(m.values()) / total:.0%})")
