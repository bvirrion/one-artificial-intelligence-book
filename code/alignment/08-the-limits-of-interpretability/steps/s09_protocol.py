from patching import HEADS, head_effects

h = HEADS.index("head.0.2")
print("claim (chapter 3): head 0.2 carries the word's first letter to the reply position")
tests = [("chapter 3's pairs, noising", {}),
         ("fresh pairs, another seed", {"seed": 2}),
         ("resample reference", {"reference": "resample"}),
         ("mean reference", {"reference": "mean"}),
         ("second task: plurals", {"family": "plural"})]
for name, change in tests:
    lost = head_effects(**change)
    rank = int((lost > lost[h]).sum()) + 1
    print(f"  {name:<28} lost {lost[h]:5.2f}, rank {rank} of {len(HEADS)}")
