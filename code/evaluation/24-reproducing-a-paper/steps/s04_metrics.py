from grading import emergence, share
from sizes import WIDTHS, columns, curve

print("the family's mean over three seeds and 400 sums, the same replies under each metric")
print(f"{'metric':<16}" + "".join(f"{'width ' + str(d):>10}" for d in WIDTHS)
      + "  jump share  emergence")
for name, metric in (("exact match", "exact"), ("digits right", "digits"),
                     ("edit distance", "edit")):
    ys = curve(columns(metric))
    sign = -1 if metric == "edit" else 1  # print the distance itself, lower is better
    print(f"{name:<16}" + "".join(f"{sign * y:10.3f}" for y in ys)
          + f"{share(ys):12.2f}{emergence(ys):11.2f}")
