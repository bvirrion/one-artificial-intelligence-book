"""A new file: the same three teams billed two ways, then the change a bill for held quota causes: team a asks for
the slots it uses, and the rest go to b and c."""
from teams import PRICE, QUOTA, SLOTS, hard, jobs

work = jobs(seed=1)
window = max(j.arrival for j in work)
for team in QUOTA:
    used = sum(j.size * j.runtime for j in work if j.team == team)
    held = QUOTA[team] * window
    print(f"team {team}: billed for use ${used * PRICE:9,.0f}, billed for its quota ${held * PRICE:9,.0f}")

use_a = sum(j.size * j.runtime for j in work if j.team == "a") / window  # slots it uses on average
largest = max(j.size for j in work if j.team == "a")
new = {"a": max(largest, round(1.5 * use_a))}
new["b"] = new["c"] = (SLOTS - new["a"]) // 2
print(f"under the quota bill, team a keeps {new['a']} slots: its largest job, and more than 1.5 times the"
      f" {use_a:.1f} it uses on average")
for team, (w, idle) in hard(work, new).items():
    print(f"hard quota, team {team} ({new[team]:2d} slots): mean wait {sum(w) / len(w):6.1f} h,"
          f" {idle / (new[team] * window):4.0%} of its slice idle")
