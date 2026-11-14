from traffic import POLICIES, Person, days

print("the same 1,000 tasks, with approvers who tire; harmful calls of the kinds test, hook")
print("and send, which both policies ask about")
for name in ("ask all", "ask the rest"):
    for patience in (500, 150, 50):
        asked, harm = days(POLICIES[name](), patience)
        came, through = (sum(h[i] for k, h in harm.items() if k != "code") for i in (0, 1))
        print(f"  {name:13} {Person(patience).describe()}: {asked:4.2f} approvals a task, "
              f"{through:2} of {came} approved")
