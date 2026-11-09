from s01_design import HEADER, SEEDS, control, curve, frozen, show
from s04_train import trained

contrastive = frozen(lambda seed: trained(seed=seed)[0])  # chapter 24's run, one per seed

if __name__ == "__main__":
    print(HEADER)
    table = curve(contrastive)
    show("contrastive (InfoNCE)", table)
    print("at 1,000 labels, per seed: " + ", ".join(f"{a:.3f}" for a in table[1_000]))
    seconds = ", ".join(f"{trained(seed=s)[2]['seconds']:.0f}" for s in SEEDS)
    print(f"pretraining seconds per seed: {seconds}")
    print(f"shuffled labels: {control(contrastive):.3f}")
