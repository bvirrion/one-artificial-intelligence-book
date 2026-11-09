from s01_fit import run

SETTINGS = {"none": {}, "dropout 0.5": {"dropout": 0.5}, "weight decay 0.1": {"decay": 0.1},
            "shifts of 2 pixels": {"shift": 2},
            "all three": {"dropout": 0.5, "decay": 0.1, "shift": 2}}

if __name__ == "__main__":
    print(f"{'regulariser':19s}" + "".join(f"{labels + ': epochs':>17s}  train  test"
                                           for labels in ("true", "random")))
    for name, setting in SETTINGS.items():
        cells = ""
        for noise in (0.0, 1.0):
            history = run(noise=noise, **setting)
            last = history[-1]
            cells += f"{len(history):17d}{last['train']:7.3f}{last['test']:6.3f}"
        print(f"{name:19s}{cells}")
