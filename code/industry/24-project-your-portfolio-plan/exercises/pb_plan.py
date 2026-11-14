"""Weekend problem: plan for a role. For each of five role families: its lines at the 10 %
threshold, a budget of 200 hours, a deadline of 31 May 2027 at 8 hours a week from Monday
16 November 2026 (the hours that fit before the deadline cap the budget), the best plan, its
coverage of the family's weight, the lines it leaves uncovered and its first milestone. Named
result: coverage per hundred hours. Budget, deadline and pace are the problem's assumptions."""
import datetime as dt

from common import step

s3, s6 = step("s03_target.py"), step("s06_budget.py")
FAMILIES = ["research scientist", "research engineer", "infrastructure and systems",
            "applied AI and data science", "software engineering"]
START, DEADLINE, PER_WEEK, BUDGET = dt.date(2026, 11, 16), dt.date(2027, 5, 31), 8, 200
weeks = (DEADLINE - START).days // 7
budget = min(BUDGET, weeks * PER_WEEK)
print(f"{weeks} weeks to the deadline at {PER_WEEK} hours: {weeks * PER_WEEK} hours; budget {budget}")
for fam in FAMILIES:
    _, lines = s3["target"](fam)
    plan, got = s6["best"](lines, budget)
    plan.sort(key=lambda p: (int(p["book"]), int(p["chapter"])))
    hours = sum(int(p["pages"]) * 2 for p in plan)
    share = got / sum(lines.values())
    left = [k for k in lines if not any(s6["covers"](p, k) for p in plan)]
    first = plan[0]
    end = START + dt.timedelta(days=7 * -(-int(first["pages"]) * 2 // PER_WEEK) - 1)
    print(f"{fam:28} {len(plan)} projects, {hours} h; coverage {share:.0%}; "
          f"per hundred hours {100 * share / hours * 100:.0f} points")
    print(f"{'':28} uncovered: {', '.join(left) or 'none'}")
    print(f"{'':28} first milestone {end:%Y-%m-%d}: B{first['book']} ch. {first['chapter']}, {first['title']}")
