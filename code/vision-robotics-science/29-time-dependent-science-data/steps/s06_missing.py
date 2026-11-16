"""A sensor that fails when the reading is high. What is missing, and what do mean
imputation and the observed readings say about the true mean and spread?"""
import numpy as np
import signals

true, observed = signals.sensor(np.random.default_rng(6))
seen = ~np.isnan(observed)
filled = np.where(seen, observed, np.nanmean(observed))
print(f"missing: {1 - seen.mean():.0%} of hours; {np.mean(~seen[true > 22]):.0%} of hours "
      f"above 22, {np.mean(~seen[true < 18]):.0%} below 18")
for name, x in (("true", true), ("observed only", observed[seen]), ("mean-imputed", filled)):
    print(f"{name:13s}: mean {x.mean():.2f}, spread {x.std():.2f}, share above 22 "
          f"{np.mean(x > 22):.1%}")
