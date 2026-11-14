from ideas import Idea, Test, career, rate

idea, test = Idea(), Test(cost=1, sensitivity=0.9, specificity=0.8)
passed = idea.prior * test.sensitivity + (1 - idea.prior) * (1 - test.specificity)
print(f"a one-day test that passes 90% of good ideas and 20% of bad ones: "
      f"{1 - passed:.0%} of ideas killed")
for name, policy in (("run every idea", None), ("test first, kill on a fail", test)):
    done = career(idea, policy)
    print(f"{name:<28}{done.mean():5.2f} results a year (formula {rate(idea, policy):.2f}), "
          f"years with none {(done == 0).mean():.1%}")
print(f"ratio: {rate(idea, test) / rate(idea):.2f}")
