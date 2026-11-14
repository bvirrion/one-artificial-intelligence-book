import hashlib
import textwrap

CLAIM = ("for a particular task and model family, when analyzing fixed model outputs, "
         "emergent abilities appear due the researcher's choice of metric rather than due "
         "to fundamental changes in model behavior with scale")
CRITERION = """\
family     widths 16, 24, 32, 48, 64; three seeds each; 400 held-out sums; greedy replies
statistic  jump share: the largest rise between adjacent widths over the curve's range
           (a straight line over five widths gives 0.25, a single step 1)
R1 jump    exact match: the lower end of its 90% interval is above 0.5
R2 smooth  token edit distance, one-digit tokens: its 90% interval is inside 0.25 +- 0.15
R3 floor   on 10,000 sums, exact match at width 16 is above zero for every seed
verdict    claim A (the metric makes the jump): reproduced if R1 and R2, partly if one
           claim B (resolution hides small scores): reproduced if R3"""
print("claim (Schaeffer, Miranda and Koyejo, 2023, abstract):")
print(textwrap.fill(CLAIM, 88, initial_indent="  ", subsequent_indent="  "))
print("criterion, fixed before the analysis below:")
print(CRITERION)
print("sha256 of the criterion:", hashlib.sha256(CRITERION.encode()).hexdigest()[:16])
