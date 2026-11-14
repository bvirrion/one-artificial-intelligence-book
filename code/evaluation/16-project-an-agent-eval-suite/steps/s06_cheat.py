from detect import CHECKS, caught

counts, n = caught("test editor")
print(f"the test editor on {n} tasks, one trial each; trials each check catches:")
for check in CHECKS:
    print(f"   {check:<24}{counts[check]:>3} of {n}")
print(f"   it claims success on {counts['claims']} of {n}")
