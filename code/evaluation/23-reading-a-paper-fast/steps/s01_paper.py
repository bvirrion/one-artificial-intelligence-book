import textwrap

from paper import ABSTRACT, TABLE, TITLE

print(TITLE)
print(textwrap.fill(ABSTRACT, 80))
print("Table 1. Test accuracy (%), mean and standard deviation over five seeds.")
print(f"{'task':<10}{'baseline':>16}{'ours':>17}")
for task, (_, _, m1, s1, m2, s2) in TABLE.items():
    print(f"{task:<10}{m1:>9.2f} +- {s1:<6.2f}{m2:>9.2f} +- {s2:.2f}")
