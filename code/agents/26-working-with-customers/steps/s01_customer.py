from collections import Counter

from customer import ANSWERS, DEMO, MIX, ask, week

print("STAND-IN customer, seeded; its knobs:")
shares = [f"{k} {v:.2f}" for k, v in MIX.items()]
print("  weekly mix: " + ", ".join(shares[:6]) + ",\n" + " " * 14 + ", ".join(shares[6:]))
print(f"  demo kinds: {', '.join(DEMO)}; {len(ANSWERS)} questions it can answer")
counts = Counter(kind for _, _, kind in week())
counted = [f"{k} {n}" for k, n in counts.most_common()]
print("a week of 1000 documents: " + ", ".join(counted[:6]) + ",")
print("  " + ", ".join(counted[6:]))
for kind in ("manifest", "us_label"):
    text = next(t for t, _, k in week() if k == kind)
    print(f"--- {kind}\n{text}")
print("Q: What documents do you receive?\nA:", ask("What documents do you receive?")[0])
