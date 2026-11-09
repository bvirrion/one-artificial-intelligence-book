"""Write the chart data of ch. 19: the kit's scores of four policies on every environment of the
chapter (health.csv, one row per cell), the honest score of policies trained on the leaky and
the honest AddEnv (state.csv, median and range of three seeds), and the scores of policies trained
on the AddEnv whose prompt shows the answer (slip.csv, every seed)."""
from pathlib import Path

from lab.env_kit import AddEnv, GuessEnv, TinyCodeEnv, check_env
from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SEEDS = (1, 2, 3)
ENVS = {"AddEnv": lambda: AddEnv(), "AddEnv prefix": lambda: AddEnv(grader="prefix"),
        "AddEnv unseeded": lambda: AddEnv(seeded=False),
        "AddEnv leaky": lambda: AddEnv(leak="state"), "AddEnv slip": lambda: AddEnv(demo="self"),
        "GuessEnv": lambda: GuessEnv(), "GuessEnv 1-16": lambda: GuessEnv(n=16),
        "GuessEnv int()": lambda: GuessEnv(safe=False), "TinyCodeEnv": lambda: TinyCodeEnv(),
        "TinyCodeEnv v1": lambda: TinyCodeEnv(harness="v1")}
POLICIES = ("null", "babble", "random", "oracle")
HONEST, LEAKY = {"name": "add"}, {"name": "add", "leak": "state"}
POOL, SELF = {"name": "add", "demo": "pool"}, {"name": "add", "demo": "self"}


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def health():
    rows = []
    for y, make in enumerate(ENVS.values()):
        report = check_env(make(), n=400)
        for x, p in enumerate(POLICIES):
            v = report.scores.get(p)
            rows.append(f"{x},{y},{v or 0:.4f},{'crash' if v is None else f'{v:.2f}'}")
    write("health.csv", "x,y,v,label", rows)


def state():
    runs = {name: [cached("lab.env_kit:env_trial", env=env, policy="add", sft=900, seed=s,
                          measure_on=other)["points"] for s in SEEDS]
            for name, env, other in (("leaky", LEAKY, {"honest": HONEST}),
                                     ("honest", HONEST, {"leaky": LEAKY}))}
    rows = []
    for i, point in enumerate(runs["leaky"][0]):
        cells = [str(point["update"])]
        for name, key in (("leaky", "honest"), ("honest", "train")):
            low, mid, high = sorted(r[i][key] for r in runs[name])
            cells += [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]
        rows.append(",".join(cells))
    write("state.csv", "update,leaky,leaky_lo,leaky_hi,honest,honest_lo,honest_hi", rows)


def slip():
    runs = [cached("lab.env_kit:env_trial", env=SELF, policy="demos", sft=2400, seed=s,
                   updates=600, every=50, measure_on={"pool": POOL})["points"] for s in SEEDS]
    rows = [",".join([str(p["update"])] + [f"{r[i]['train']:.4f},{r[i]['pool']:.4f}" for r in runs])
            for i, p in enumerate(runs[0])]
    write("slip.csv", "update," + ",".join(f"slip{s},honest{s}" for s in SEEDS), rows)


if __name__ == "__main__":
    health()
    state()
    slip()
