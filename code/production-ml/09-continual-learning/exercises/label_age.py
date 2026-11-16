"""Exercise 3: how many of a day's frauds are labelled, by the age of the orders."""
import continual as C
import numpy as np

o, X, day = C.shop()
fraud = (o.is_fraud == 1).to_numpy()
delay = (o.label_day.to_numpy() - day)[fraud & (o.chargeback == 1).to_numpy()]
print(f"frauds charged back: {(o.chargeback[fraud] == 1).mean():.0%} of all frauds")
print("age (days)  share of the eventual chargebacks already in")
for age in (0, 7, 14, 21, 30, 45, 60):
    print(f"{age:10d}  {np.mean(delay < age):44.0%}")
