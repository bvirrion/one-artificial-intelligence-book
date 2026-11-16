from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s04_unscaled import judge, line  # chapter 19
from s06_symptom import unit  # chapter 18
from s07_dit import dit, losses

if __name__ == "__main__":
    for name, label in (("dit-p4", "adaLN-Zero"), ("dit-p4-random", "random modulation")):
        model, saved = dit(name)
        gates = model.blocks[0].ada.weight.abs().mean()
        print(f"{label:17}: first block's modulation weights, mean |w| {gates:.4f}")
        print("  loss per 1,000 steps: " + " ".join(f"{v:.3f}" for v in losses(saved)))
        print(line("  samples", judge(unit(saved))))
