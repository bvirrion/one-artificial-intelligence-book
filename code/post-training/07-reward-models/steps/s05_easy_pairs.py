from lab.preference import accuracy
from lab.rm_trials import chapter_pairs, chapter_rm

rm = chapter_rm(seed=2)  # the model of the last step, trained once and cached
held = chapter_pairs(seed=2)[1]
groups = {"different lengths": [p for p in held if len(p[1]) != len(p[2])],
          "same length": [p for p in held if len(p[1]) == len(p[2])]}
groups["one says Sure, one not"] = [p for p in held if ("Sure" in p[1]) != ("Sure" in p[2])]
groups["both or neither say Sure"] = [p for p in held if ("Sure" in p[1]) == ("Sure" in p[2])]
print(f"all {len(held)} held-out pairs: accuracy {accuracy(rm, held):.3f}")
for name, pairs in groups.items():
    print(f"{name:<26} {len(pairs):4d} pairs  accuracy {accuracy(rm, pairs):.3f}")
