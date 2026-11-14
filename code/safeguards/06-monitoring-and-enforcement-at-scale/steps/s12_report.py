import lab.abuse as ab
from lab.quality import wilson

tr = ab.traffic()  # s01's fortnight, reported week by week
score = ab.code_classifier()
sig = ab.signals(tr, score, ab.threshold(score, 0.01))
flag = sig["code"] | sig["junk"]
r = ab.ladder(tr, flag, flag.mean(), 0.05, group=ab.link_accounts(tr, sig["junk"]))
print("week  requests  flagged per 1,000    warned  suspended  clusters shown (k = 10)")
for w in (0, 1):
    m = (tr.day // 7) == w
    k, n = int(flag[m].sum()), int(m.sum())
    lo, hi = wilson(k, n)
    new = {lv: sum(7 * w <= got.get(lv, -1) < 7 * w + 7 for got in r["reached"].values())
           for lv in ("warn", "suspend")}
    shown = len(ab.summaries(ab.clusters_by_text(tr, m), k=10))
    print(f"{w + 1:>4}  {n:>8,}  {1000 * k / n:5.2f} ({1000 * lo:.2f}-{1000 * hi:.2f})",
          f"{new['warn']:>8}  {new['suspend']:>9}  {shown:>8}")
print("units suspended in the fortnight:",
      sum("suspend" in got for got in r["reached"].values()),
      "- no cluster of fewer than 10 accounts is reported")
