from s01_design import HEADER, SEEDS, control, curve, frozen, show
from s02_simsiam import networks, trained

VICREG = {"trainer": "s07_vicreg:vicreg"}
vicreg = frozen(lambda seed: networks(**VICREG, seed=seed)[0])


def readings(record, after=100):
    """The collapse detector along a run, from the warm-up of chapter 25 on."""
    return [value for step, value in record["spreads"] if step >= after]


if __name__ == "__main__":
    print(HEADER)
    table = curve(vicreg)
    show("non-contrastive (VICReg)", table)
    print("at 30 labels, per seed: " + ", ".join(f"{a:.3f}" for a in table[30]))
    for seed in SEEDS:
        record = trained(**VICREG, seed=seed)[1]
        print(f"seed {seed}: detector from step 100 at least {min(readings(record)):.4f}, "
              f"{record['seconds']:.0f} s")
    print(f"shuffled labels: {control(vicreg):.3f}")
    record = trained(stop=False)[1]  # chapter 25's SimSiam without its stop-gradient
    first = next(step for step, value in record["spreads"] if step >= 100 and value < 0.02)
    print(f"SimSiam, no stop-gradient: detector {dict(record['spreads'])[first]:.4f} at step "
          f"{first}; stopping there saves {1 - first / 1_000:.0%} of the run")
