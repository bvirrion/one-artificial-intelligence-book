from collections import Counter

import numpy as np
from criteria import evaluate, judge
from impact import minutes
from lab.evalstats import unpaired_diff
from rollout import served
from traffic import CLIENTS, held, week

sent = [m for w in range(5, 9) for m in week(w) if served(m[0], 1.0)]
results = evaluate([m[1:] for m in sent], 2)
off = Counter(r["meta"]["kind"] for r in results.records if r["detail"] == "handoff")
print("ROLLOUT REPORT: the help-desk assistant, version 2, weeks 5 to 8, all clients served")
print("it does not answer, and hands to a clerk:")
print(f"  every message not about a status or a help page: {off['other']}")
print(f"  help questions with none of their page's words, or not asked: {off['faq']}")
print(f"  status questions on an exception, or with an id it cannot read: {off['status']}")
total = sum(off.values())
print(f"  in all {total} of {len(sent)} messages, {total / len(sent):.3f}")
for name, sense, bar, n, iv, word in judge(results):
    print(f"  {name:13} {sense} {bar:.2f}  n {n:4}  {iv.fmt():22} {word}")
out = np.array([held(c) for c in range(CLIENTS)])
spent = sum(minutes(week(w)) for w in range(5, 9)) / 4  # clerk minutes a client a week
d = unpaired_diff(spent[~out], spent[out]).interval
saved = [-x * (~out).sum() / 60 for x in (d.estimate, d.high, d.low)]
print("impact, against the holdout: {:.0f} clerk hours saved a week [{:.0f}, {:.0f}]"
      .format(*saved))
print("reverse the decision if: a wrong answer's upper end passes 0.01; handled falls below")
print("  0.60; a new way of writing ids, or a new kind of message, shows in a weekly sample")
