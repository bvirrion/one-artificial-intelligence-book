import torch
from lab.genzoo import fashion_classifier
from s01_acceptance import reference
from s06_symptom import NAMES, unit
from s08_fix import fixed


def by_class(x):
    """For each class the reader picks: the share of images, and of those, the share it is
    sure of (probability at least 0.9)."""
    p = fashion_classifier().probs(x)
    label, sure = p.argmax(1), p.max(1).values >= 0.9
    share = torch.bincount(label, minlength=10) / len(x)
    sure_share = torch.bincount(label, sure.float(), minlength=10) / torch.bincount(
        label, minlength=10).clamp(min=1)
    return share, sure_share


if __name__ == "__main__":
    ref, x = reference(), unit(fixed()[1])
    (rs, rc), (ss, sc) = by_class(ref), by_class(x)
    print("class        test share  sure    samples share  sure")
    for i, name in enumerate(NAMES):
        print(f"{name:10} {rs[i]:10.3f} {rc[i]:6.3f}   {ss[i]:12.3f} {sc[i]:6.3f}")
    print(f"all        {'':10} {(rs * rc).sum():6.3f}   {'':12} {(ss * sc).sum():6.3f}")
