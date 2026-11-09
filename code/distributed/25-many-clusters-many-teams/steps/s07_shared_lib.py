"""A new file: in week 2 the shared library common publishes 1.5, whose split keeps 95 per cent of the data for
training instead of 90. Nobody on the three teams changes a line."""
from shared import TEAMS, WEEK1, WEEK2, run

for team in TEAMS:
    (v1, before), (v2, after) = run(WEEK1, team), run(WEEK2, team)
    print(f"{team:6s} week 1 common {v1['common']}: {before:.4f}   week 2 common {v2['common']}: {after:.4f}"
          f"   {'changed' if after != before else 'same'}")
