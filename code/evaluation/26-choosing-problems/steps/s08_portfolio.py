from ideas import Idea, career

SAFE, LONG = Idea(prior=0.3), Idea(prior=0.03, value=15)  # a long shot: rare and large
print(f"long shots{'value a year':>14}{'sd':>6}{'years with nothing':>20}"
      f"{'of 5 years':>12}")
for share in (0.0, 0.2, 0.5, 1.0):
    done = career(SAFE, years=4000, other=(share, LONG))
    five = done.reshape(-1, 5).sum(axis=1)
    print(f"{share:10.0%}{done.mean():14.2f}{done.std():6.2f}{(done == 0).mean():20.1%}"
          f"{(five == 0).mean():12.1%}")
