from criteria import AGREED, fingerprint, judge
from customer import DEMO, demo
from system import grade

graded = grade(demo())
after = {k: ("straight", sum(g[1] for g in graded if g[0] == k)  # written from the results
             / sum(g[0] == k for g in graded)) for k in DEMO}
runs = [("written after the demo, judged on the estimate", after, False),
        ("agreed before building", AGREED, True)]
for title, criteria, interval in runs:
    print(f"{title}, fingerprint {fingerprint(criteria)}:")
    rows = judge(graded, criteria, interval)
    for label, measure, threshold, n, word, iv in rows:
        shown = iv.fmt() if iv else "-"
        print(f"  {label:9} {measure:8} >= {threshold:.2f}  n {n:3}  {shown:22} {word}")
    print(f"  {sum(r[4] == 'met' for r in rows)} met, {sum(r[4] == 'no data' for r in rows)}"
          f" with no data, of {len(rows)}")
