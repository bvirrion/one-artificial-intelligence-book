"""Weekend problem: what production says about B against A. The offline suite, the offline score
reweighted to the traffic mix, the graded traffic sample at four sizes, and the retry rate."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import harness as h  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402
from lab.privacy import scrub  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from signals import outcomes  # noqa: E402
from traffic import VERSIONS, answer_of, serve, week  # noqa: E402

convs = week()
share = {f: n / len(convs) for f, n in Counter(c.family for c in convs).items()}
offline = h.Suite.from_tasks("offline", make_tasks(600, seed=1))
res = {v: h.run(offline, h.LabModel(*assistant(**kw), v)) for v, kw in VERSIONS.items()}
print(f"offline: {res['A'].compare(res['B']).line()}")
fam = {v: {f: iv.estimate for f, iv in r.score(by="family").items()} for v, r in res.items()}
print(f"reweighted: B - A {sum(share[f] * (fam['B'][f] - fam['A'][f]) for f in share):+.3f}")
grade = {v: [float(r.strip() == answer_of(scrub(c.text))) if answer_of(scrub(c.text)) else None
             for r, c in zip(serve(v, convs), convs, strict=True)] for v in VERSIONS}
order = random.Random(0).sample(range(len(convs)), len(convs))  # the reviewers' queue
for n in (300, 600, 1200, 2400, len(convs)):
    ids = [i for i in order[:n] if grade["B"][i] is not None]
    d = paired_diff([grade["B"][i] for i in ids], [grade["A"][i] for i in ids])
    print(f"graded traffic, first {n:>4} reviewed: B - A {d.interval.fmt()}  p {d.p:.2g}")
retry = {v: [float(a == "retry") for _, a in outcomes(v, convs)] for v in VERSIONS}
own = [i for i, c in enumerate(convs) if c.own]
print(f"retried: B - A {paired_diff(retry['B'], retry['A']).interval.fmt()}")
print(f"own wordings, all {len(own)}: B - A "
      f"{paired_diff([grade['B'][i] or 0 for i in own], [grade['A'][i] or 0 for i in own]).interval.fmt()}")
