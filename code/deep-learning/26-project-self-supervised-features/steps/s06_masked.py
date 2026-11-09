from s01_design import HEADER, SEEDS, curve, frozen, show
from s02_simsiam import trained
from s08_mae import MAE

SETTINGS = {"trainer": "s08_mae:mae", "ratio": 0.75, "hidden_only": True, "lr": 1e-3}


def mae(seed):
    """Chapter 25's masked autoencoder, trained with this seed."""
    model = MAE(seed=seed)
    model.load_state_dict(trained(**SETTINGS, seed=seed)[0]["mae"])
    return model.eval()


masked, untrained = frozen(mae), frozen(lambda seed: MAE(seed=seed).eval())

if __name__ == "__main__":
    print(HEADER)
    show("masked autoencoder", curve(masked))
    show("untrained transformer", curve(untrained))
    seconds = ", ".join(f"{trained(**SETTINGS, seed=s)[1]['seconds']:.0f}" for s in SEEDS)
    print(f"pretraining seconds per seed: {seconds}")
