from ideas import Idea, Test, rate

test = Test(1, 0.9, 0.8)
print(f"{'prior':>6}{'run every idea':>16}{'test first':>12}   results a year, by formula")
for prior in (0.05, 0.1, 0.15, 0.2, 0.3):
    print(f"{prior:6.2f}{rate(Idea(prior)):16.2f}{rate(Idea(prior), test):12.2f}")
target = rate(Idea(0.1), test)
needed = target / rate(Idea(1.0))  # the prior at which running every idea does as well
print(f"without a test, taste must raise the prior from 0.1 to {needed:.3f} "
      f"({needed / 0.1:.1f} times) to match")
better = Test(1, 0.95, 0.9)  # taste in tests: a sharper day of work
print(f"a sharper test (0.95, 0.90) at a prior of 0.1: {rate(Idea(0.1), better):.2f}")
