from statistics import median

from lab.sft import cached

# What a team can see without the checker, next to what it cannot: medians of seeds 1-3. The
# first-word entropy is in bits; the character distance is the total variation between the
# prompts' character frequencies and those of real prompts.
runs = [cached("lab.sft:synthetic_trial", seed=s)["generations"] for s in (1, 2, 3)]
print("     checker:              no checker:")
print("gen  suite score  right  duplicates  first-word entropy  char distance")
for g in range(5):
    d = [r[g]["data"] for r in runs]
    keys = ("right", "duplicates", "first_entropy", "char_tv")
    cells = [median(x[k] for x in d) for k in keys]
    print(f"{g:3d}  {median(r[g]['score'] for r in runs):11.2f}  {cells[0]:5.3f}"
          f"  {cells[1]:10.3f}  {cells[2]:18.3f}  {cells[3]:13.3f}")
