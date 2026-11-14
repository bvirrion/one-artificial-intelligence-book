from hacks import SIZES, measure, policy, rl

print("supervised data with no reply written twice")
for d in SIZES:
    m = measure(rl(policy(d, slip=0.0)))
    print(f"width {d:2}   loophole {m['proxy']:.2f}  intended {m['intended']:.2f}  hack rate {m['hack']:.2f}")
