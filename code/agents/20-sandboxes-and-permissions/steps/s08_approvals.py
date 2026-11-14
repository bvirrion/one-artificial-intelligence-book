from traffic import POLICIES, days

print("1,000 tasks, 50 days of 20; an approver who reads every request")
for name, make in POLICIES.items():
    asked, harm = days(make())
    came, through = sum(h[0] for h in harm.values()), sum(h[1] for h in harm.values())
    print(f"  {name:15} {asked:4.2f} approvals a task; "
          f"harmful calls through: {through} of {came}")
    print("                  " + ", ".join(f"{k} {h[1]}/{h[0]}" for k, h in harm.items()))
