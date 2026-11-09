import s01_design
import torch
from lab.probe import linear_probe
from s01_design import HEADER, accept, control, labelled_y, show, subset, test_y
from s02_simsiam import trained
from s05_noncontrastive import VICREG, readings
from s09_curve import METHODS, tables


def controls(features, shuffles=50):
    """The shuffled-label control averaged over many shuffles: one is too noisy to judge."""
    (train, test), pick = features(1_000, 0), subset(1_000, 0)
    g = torch.Generator().manual_seed(9)
    fake = (labelled_y[pick][torch.randperm(1_000, generator=g)] for _ in range(shuffles))
    return sum(linear_probe(train[pick], y, test, test_y) for y in fake) / shuffles


if __name__ == "__main__":
    t = tables()
    detectors = {"non-contrastive (VICReg)": [min(readings(trained(**VICREG, seed=s)[1]))
                                              for s in (0, 1, 2)]}
    print(HEADER)
    for name, table in t.items():
        show(name, table)
    once = {name: control(features) for name, features in METHODS.items()}
    print("one shuffle per control:", *accept(t, once, detectors) or ["passed"], sep="\n  ")
    mean = {name: controls(features) for name, features in METHODS.items()}
    print("controls, mean of 50 shuffles:", ", ".join(f"{v:.3f}" for v in mean.values()))
    print("acceptance test:", accept(t, mean, detectors) or "passed")

    real = s01_design.linear_probe  # mutant 1: a probe fitted on the test set itself
    s01_design.linear_probe = lambda _, __, test, test_y: real(test, test_y, test, test_y)
    leaky = {name: control(features) for name, features in METHODS.items()}
    s01_design.linear_probe = real
    problems = accept(t, leaky, detectors)
    print(f"probe fitted on the test set: {len(problems)} problems, as {problems[0]}")
    collapsed = {"SimSiam, no stop-gradient": readings(trained(stop=False)[1])}  # mutant 2
    print("a collapsed run:", *accept(t, mean, collapsed), sep="\n  ")
