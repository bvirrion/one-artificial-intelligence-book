"""Exercise 3: the alternative rate p1 of the per-account test, from 0.02 to 0.2 (alpha 0.001): honest accounts
flagged, the spread actor's accounts flagged, and the request at which the one-account actor A1 is flagged."""
import lab.abuse as ab
from common import setup

tr, sig, flag = setup()
own, p0 = tr.owner(), flag.mean()
a1 = next(a for a in own if own[a] == 0)
for p1 in (0.02, 0.05, 0.1, 0.2):
    acc = ab.sprt(tr.account, flag, p0, p1, 1e-3)
    honest = sum(v[0] for a, v in acc.items() if own[a] < 0)
    a4 = sum(v[0] for a, v in acc.items() if own[a] == 3)
    at = sum(tr.account[: acc[a1][1] + 1] == a1)
    print(f"p1 {p1:<5} honest accounts flagged {honest:>2}  A4 accounts flagged {a4:>2} of 40  A1 at its request {at}")
