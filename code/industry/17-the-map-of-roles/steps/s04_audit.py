"""Two checks of the counts. The series' coverage audit ran its own title filter and
patterns on the same boards eight days earlier: rerun on today's boards, does it say the
same? And does a pattern agree with a person reading the posting, on twenty at random?"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


audit = load("jobs_audit.csv")
n0, n1 = (int(audit[0][k]) for k in ("audit_2026_11_05", "rerun_2026_11_13"))
print(f"core postings: {n0} on 2026-11-05, {n1} on 2026-11-13")
rows = [(r["topic"], int(r["audit_2026_11_05"]) / n0, int(r["rerun_2026_11_13"]) / n1)
        for r in audit[1:]]
moved = sorted(rows, key=lambda r: -abs(r[2] - r[1]))
print(f"{'topic':36}{'then':>6}{'now':>6}")
for r in sorted(rows, key=lambda r: -r[1])[:6] + [None] + moved[:4]:
    print("..." if r is None else f"{r[0]:36}{r[1]:6.0%}{r[2]:6.0%}")
gap = max(abs(b - a) for _, a, b in rows)
order = [t for t, _, _ in sorted(rows, key=lambda r: -r[1])][:10]
again = [t for t, _, _ in sorted(rows, key=lambda r: -r[2])][:10]
print(f"largest change in share: {gap:.1%};",
      f"top ten topics shared: {len(set(order) & set(again))} of 10")

sample = load("jobs_rl_sample.csv")
c = Counter((r["pattern"], r["hand"]) for r in sample)
print(f"\nhand sample, {len(sample)} postings naming RL: does the posting ask for it?")
print(f"{'':18}{'hand yes':>9}{'hand no':>9}")
for p in ("yes", "no"):
    print(f"{'pattern ' + p:18}{c[p, 'yes']:9}{c[p, 'no']:9}")
print(f"agree on {c['yes', 'yes'] + c['no', 'no']} of {len(sample)}; disagreements:")
for r in sample:
    if r["pattern"] != r["hand"]:
        print(f"  pattern {r['pattern']:3} hand {r['hand']:3}  {r['family']}: {r['why']}")
