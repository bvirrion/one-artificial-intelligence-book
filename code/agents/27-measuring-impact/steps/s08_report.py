from chatbot import AGAIN, MINUTES, logs
from desk import HOLDOUT, LAUNCH, desk
from lab.evalstats import unpaired_diff
from scipy.stats import binomtest

tickets, joined, held = desk()
known, weeks = joined < LAUNCH, 26  # the holdout ran half a year
rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
treated, holdout = rate[~held[known]], rate[held[known]]
diff = unpaired_diff(treated, holdout).interval
effect = [x / holdout.mean() for x in (diff.estimate, diff.low, diff.high)]
avoided = [-x * len(treated) for x in (diff.estimate, diff.high, diff.low)]
drafted, minutes, reopened = logs(4000)
total = minutes + reopened * MINUTES * AGAIN
net = unpaired_diff(total[~drafted], total[drafted]).interval
check = binomtest(int(held[known].sum()), int(known.sum()), HOLDOUT).pvalue
print("IMPACT REPORT: the support assistant, launched in week", LAUNCH)
print("  effect on tickets: {:+.3f} [{:+.3f}, {:+.3f}] a customer".format(*effect))
print("  tickets avoided a week: {:.0f} [{:.0f}, {:.0f}]".format(*avoided))
print(f"  agent minutes saved by drafts, reopened included: {net.fmt(2)} a ticket")
print(f"rests on: {known.sum()} customers there at launch, {held[known].mean():.4f} held out")
print(f"  by a hash of the id (asked {HOLDOUT}, p = {check:.2f}); {weeks} weeks from launch;")
print("  drafts assigned at random to 4000 tickets; deflection rate not used")
print("does not cover: customers who joined later; whether questions were resolved")
