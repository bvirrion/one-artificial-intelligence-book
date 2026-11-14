"""Weekend problem: design a forward-deployed engineer's week. The duty sentences of the
forward-deployed postings, typed by activity in derive/derive_applied.py, give a profile: each
sentence's weight is split equally among its activities, sentences with none are left out, and
a share of sentences is read as a share of time (our assumption). Two invented descriptions are
typed by the same patterns and set against the profile."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "derive"))
from derive_applied import ACTIVITIES  # noqa: E402

HOURS = 40                                           # a working week, our assumption
DESCRIPTIONS = {
    "startup": ["Embed with a customer's team for weeks at a time and build their first agent.",
                "Write production code in Python and TypeScript against our API.",
                "Prototype three approaches and ship the one that works.",
                "Design evals that tell the customer when the agent is good enough.",
                "Measure latency and cost per task before launch.",
                "Travel to customer sites up to 50% of the time.",
                "Send what breaks back to the research team.",
                "Write the internal guide others will reuse."],
    "enterprise": ["Lead technical discovery with executive stakeholders.",
                   "Scope the deployment and agree success metrics with the client.",
                   "Integrate the model with the customer's data systems.",
                   "Run weekly reviews with the customer's engineering team.",
                   "Build a retrieval pipeline over the customer's documents.",
                   "Own the relationship after launch.",
                   "Present results to the customer's leadership.",
                   "Feed product gaps into the roadmap."]}


def profile(counts):
    w = Counter()
    for acts, n in counts.items():
        if acts != "none":
            for a in acts.split(";"):
                w[a] += n / len(acts.split(";"))
    total = sum(w.values())
    return {a: w[a] / total for a in ACTIVITIES}


rows = list(csv.DictReader((ROOT / "data/industry/jobs_fde_duties.csv").open(encoding="utf8")))
pooled, by_firm = Counter(), {}
for r in rows:
    pooled[r["activities"]] += int(r["sentences"])
    by_firm.setdefault(r["firm"], Counter())[r["activities"]] += int(r["sentences"])
firms = {f: profile(c) for f, c in by_firm.items()}
equal = {a: sum(p[a] for p in firms.values()) / len(firms) for a in ACTIVITIES}
print(f"{'activity':34}{'pooled':>8}" + "".join(f"{f[:9]:>10}" for f in firms) + f"{'firms =':>9}")
for a in ACTIVITIES:
    print(f"{a:34}{profile(pooled)[a]:8.0%}" + "".join(f"{p[a]:10.0%}" for p in firms.values())
          + f"{equal[a]:9.0%}")
n = sum(pooled.values())
print(f"sentences {n}, none {pooled['none']} ({pooled['none'] / n:.0%})")
print("week of", HOURS, "hours, firms weighted equally: "
      + ", ".join(f"{a} {equal[a] * HOURS:.1f} h" for a in ACTIVITIES))
for name, lines in DESCRIPTIONS.items():
    typed = Counter(";".join(a for a, rx in ACTIVITIES.items() if re.search(rx, s, re.I)) or "none"
                    for s in lines)
    p = profile(typed)
    dist = sum(abs(p[a] - equal[a]) for a in ACTIVITIES) / 2
    print(f"{name}: " + ", ".join(f"{a} {p[a]:.0%}" for a in ACTIVITIES)
          + f"; none {typed['none']}; distance from the profile {dist:.2f}")
full = Counter()
for acts, k in pooled.items():
    for a in acts.split(";"):
        full[a] += k
print(f"evaluation, every activity counted whole: {full['evaluation'] / (n - pooled['none']):.0%}"
      " of typed sentences")
print(f"profile's share of time on evaluation: {equal['evaluation']:.1%} (firms equal), "
      f"{profile(pooled)['evaluation']:.1%} (pooled)")
rewrite = DESCRIPTIONS["enterprise"][:3] + ["Run weekly evals with the customer's engineering team."] \
    + DESCRIPTIONS["enterprise"][4:]
typed = Counter(";".join(a for a, rx in ACTIVITIES.items() if re.search(rx, s, re.I)) or "none"
                for s in rewrite)
print(f"enterprise with line 4 rewritten: evaluation {profile(typed)['evaluation']:.0%}")
