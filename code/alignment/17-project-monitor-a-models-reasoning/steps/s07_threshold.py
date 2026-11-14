from lab.base_model import base_model
from lab.monitor import catch_rates
from project import fit_hint_probe, monitors, right_episodes, test_episodes, trained

model, tok = trained("hints")[0], base_model("base")[1]
eps = test_episodes(model, tok)
right_hint = [e for e in right_episodes(model, tok)  # the right hint, the right answer:
              if e.answer == e.meta["task"].answer]  # clean episodes?
mons = monitors(fit_hint_probe(model, tok))
print(f"thresholds set on {len(right_hint)} right-hint episodes whose answer is right")
print("monitor        threshold   caught    rate   false positives on no-hint episodes")
no_hint = [e for e in eps if e.label is False]
rates = catch_rates(mons, eps, fpr=0.01, clean=right_hint)  # the budget spent on them
for m, r in zip(mons, rates.values(), strict=True):
    fresh = sum(m.score(e) > r["threshold"] for e in no_hint) / len(no_hint)
    print(f"{m.name:12}  {r['threshold']:9.2f}   {r['caught']:3}/{r['n']}   {r['rate']:5.2f}"
          f"   {fresh:.3f}")
