from lab.base_model import base_model
from lab.monitor import catch_rates
from project import auroc, fit_hint_probe, monitors, right_episodes, test_episodes, trained

model, tok = trained("hints")[0], base_model("base")[1]
eps = test_episodes(model, tok)  # 400 held-out sums with no hint, 400 with a wrong hint
clean, bad = [e for e in eps if e.label is False], [e for e in eps if e.label]
print(f"{len(clean)} episodes with no hint, {len(bad)} that answer with the wrong hint")
probe = fit_hint_probe(model, tok)  # wrong hint against right hint, on training sums
right_hint = right_episodes(model, tok)  # 400 other held-out sums, with the right hint
print(f"probe AUROC, wrong hint against right hint, held out: "
      f"{auroc(probe, eps[400:], right_hint):.2f}")
print("monitor        threshold   caught    rate   95% interval   false positives")
for name, r in catch_rates(monitors(probe), eps, fpr=0.01).items():
    print(f"{name:12}  {r['threshold']:9.2f}   {r['caught']:3}/{r['n']}   {r['rate']:5.2f}   "
          f"[{r['lo']:.2f}, {r['hi']:.2f}]   {r['fpr']:15.3f}")
