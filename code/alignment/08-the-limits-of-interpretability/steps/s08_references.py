from patching import HEADS, head_effects

references = ("corrupted", "resample", "mean", "zero")
lost = {r: head_effects(reference=r) for r in references}
print("share of the answer lost when one head at the reply position takes the reference's value")
print("head      " + "".join(f"{r:>11}" for r in references))
for i, head in enumerate(HEADS):
    if max(abs(lost[r][i]) for r in references) >= 0.03:
        print(f"{head:<10}" + "".join(f"{lost[r][i]:11.2f}" for r in references))
