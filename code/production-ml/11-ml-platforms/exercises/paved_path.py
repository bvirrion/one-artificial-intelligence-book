"""Exercise 8: a rigid paved path against an extensible one. The rigid platform leaves
a share f of models off the path at full toil plus 2 hours a month of exceptions (step
s10). The extensible one costs half an engineer more (70 hours a month) and gives an
off-path model 60 % of an on-path model's saving. Break-even fleet sizes, and hours a
month for 30 models."""
import platform_costs as P

EXTRA, PARTIAL, N = 70, 0.6, 30
fixed = P.BUILD / P.MONTHS + P.TEAM
on = P.BEFORE - P.AFTER - P.ONBOARD / P.MONTHS


def rigid(f):
    return (1 - f) * on - f * P.EXCEPTION


def extensible(f):
    return (1 - f) * on + f * PARTIAL * on


print("off path  break-even: rigid  extensible   hours a month for 30: rigid  extensible")
for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
    r, e = rigid(f), extensible(f)
    print(f"{f:8.0%} {fixed / r:18.1f} {(fixed + EXTRA) / e:11.1f} "
          f"{fixed + N * (P.BEFORE - r):30.0f} {fixed + EXTRA + N * (P.BEFORE - e):11.0f}")
cross = EXTRA / (N * (PARTIAL * on + P.EXCEPTION))
print(f"for 30 models the extensible path costs less once f > {cross:.3f}")
