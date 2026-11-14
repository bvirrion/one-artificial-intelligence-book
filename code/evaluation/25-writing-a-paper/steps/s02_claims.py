from claimmap import LIMITS, MAP
from evidence import flat

values = flat()
for name, claim in MAP.items():
    print(f"{name:<14}{claim.text}")
    print(f"{'':<14}shown in {claim.shown}; test passes: {claim.test(values)}")
    for key in claim.evidence:
        found = {k: x for k, x in values.items() if k == key or k.startswith(key + "/")}
        print(f"{'':<14}  {key} = " + ", ".join(f"{x:.6g}" if isinstance(x, float) else str(x)
                                                  for x in found.values()))
print("limitations: " + ", ".join(LIMITS))
