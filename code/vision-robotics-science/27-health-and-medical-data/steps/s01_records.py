"""Generated records for three hospitals, 3,000 patients each: each site's parameters, then
how many visits are ill, how many tested, and how many recorded as having the condition."""
import records

for site, p in records.SITES.items():
    print(f"site {site}: age {p['age']}, severity {p['severity']:+.1f}, testing "
          f"{p['test_a']:+.1f} {p['test_b']:+.1f} x symptoms, glucose in {p['unit']}")
for site in records.SITES:
    r = records.records(site, 3000, seed=0)
    missed = (r["ill"] & ~r["tested"]).sum() / r["ill"].sum()
    print(f"site {site}: {len(r['ill']):,} visits; ill {r['ill'].mean():5.1%}, tested "
          f"{r['tested'].mean():5.1%}, recorded {r['label'].mean():4.1%}; "
          f"ill but untested {missed:.0%}")
first = records.records("B", 3000, seed=0)
print("a visit at B:", ", ".join(f"{k} {first[k][0]:g}" for k in records.FEATURES))
