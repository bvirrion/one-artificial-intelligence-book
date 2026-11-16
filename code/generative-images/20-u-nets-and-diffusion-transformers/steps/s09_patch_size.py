from lab.denoisers import DiT
from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s04_unscaled import judge, line  # chapter 19
from s06_cost import step_cost  # chapter 19
from s06_symptom import unit  # chapter 18
from s07_dit import dit, losses

if __name__ == "__main__":
    for name, patch in (("dit-p4", 4), ("dit-p7", 7)):
        flops = step_cost(DiT(1, 28, patch=patch, d=64, layers=4), (1, 28, 28), repeats=1)[0]
        model, saved = dit(name)
        print(f"patch {patch}: {model.tokens} tokens of {patch * patch} pixels,"
              f" {flops / 1e9:.2f} GFLOP per step of 32, last loss {losses(saved)[-1]:.3f}")
        print(line("  samples", judge(unit(saved))))
