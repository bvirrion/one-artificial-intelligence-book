from paperchecks import counts

print("GPT-2 (Radford et al., 2019), Winograd Schema Challenge, 273 examples")
print(f"  70.70%: {counts(70.70, 273)} right")
print("GPT-3 (Brown et al., 2020), Table C.1, Winograd test, few-shot")
rows = {"all": (88.6, 273), "dirty": (90.2, 164), "clean": (86.2, 109)}
k = {name: counts(acc, n, decimals=1) for name, (acc, n) in rows.items()}
for name, (acc, n) in rows.items():
    print(f"  {name:<6}{acc:5.1f}% of {n}: {k[name]} right")
print(f"  counts add up: {164 + 109 == 273}; right answers add up: "
      f"{k['dirty'][0] + k['clean'][0] == k['all'][0]}")
print(f"  clean share {100 * 109 / 273:.1f}%, dirty share {100 * 164 / 273:.1f}%; "
      "the text: the analysis flagged 45%")
print(f"  clean against all: {100 * (86.2 - 88.6) / 88.6:+.1f}% relative")
