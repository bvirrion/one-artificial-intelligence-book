"""Stage 5: the monitors the design asked for, on a simulated week after launch, with
one fault planted on day 4: a renamed key drops most shoppers' history (chapter 28)."""
import numpy as np
import pandas as pd
import subshop as shop
from lab.driftdetect import psi

ranker = shop.train_ranker()
print("day  no history  rule  top score PSI  take rate  alerts")
reference = None
for k, d in enumerate(range(106, 113)):
    users, wanted, day = shop.events(3_000, d, d + 1, seed=100 + d)
    rng = np.random.default_rng(d)
    lost = (rng.random(len(users)) < 0.6) if k >= 3 else np.zeros(len(users), bool)
    seen = np.where(lost, -1, users)  # what the service sees: -1 has no history
    no_history = np.array([u not in shop.HISTORY for u in seen])
    rule = ~shop.KNOWN[wanted]
    slates = shop.old_rule(wanted, day)
    cands = shop.candidates(wanted[~rule], day[~rule])
    slates[~rule] = shop.rank(ranker, seen[~rule], wanted[~rule], cands)
    x = shop.features(seen[~rule], wanted[~rule], slates[~rule][:, :1])[:, 0]
    with shop.torch.no_grad():
        top = ranker(shop.torch.tensor(x, dtype=shop.torch.float32)).numpy()
    _, taken = shop.show(users, wanted, slates, day, seed=200 + d)
    reference = top if reference is None else reference
    drift = psi(pd.Series(reference), pd.Series(top))
    alerts = [name for name, bad in (("inputs", no_history.mean() > 0.05),
                                     ("scores", drift > 0.2)) if bad]
    print(f"{d:3d} {no_history.mean():11.3f} {rule.mean():5.3f} {drift:14.3f}"
          f" {np.mean(taken >= 0):10.3f}  {', '.join(alerts) or '-'}")
