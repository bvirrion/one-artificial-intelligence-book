"""Ch. 25's evidence: chapter 24's runs and their statistics written once to JSON results
files, read back flat by every step; and one run of the family trained again for longer,
for the rerun of s06."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "24-reproducing-a-paper" / "steps"))
import grading as G  # noqa: E402
import torch  # noqa: E402
from lab import reasoning as R  # noqa: E402
from lab.pocket import pocket_model  # noqa: E402
from lab.runcache import cached_run, fingerprint  # noqa: E402
from sizes import SEEDS, SPEC, TRAIN, WIDTHS, model, tasks  # noqa: E402

RESULTS, DRAFTS = HERE.parent / "results", HERE.parent / "drafts"
METRICS = ("exact", "digits", "edit")
SETTINGS = {"widths": list(WIDTHS), "seeds": list(SEEDS), "digits": SPEC["digits"],
            "updates": SPEC["updates"], "items": 400, "large items": 10_000, "draws": 2000,
            "level": 0.90, "bar": 0.5, "line share": 0.25, "margin": 0.15}


def grade(replies, n=400) -> dict:
    """Each metric's score per sum, higher is better, as chapter 24 grades them."""
    pairs = list(zip(tasks(n), replies, strict=True))
    return {"exact": [float(R.grade_add(t, r)) for t, r in pairs],
            "digits": [G.digits_right(r, t.answer) for t, r in pairs],
            "edit": [-G.edit(G.tokens(G.answer(r)), G.tokens(t.answer)) for t, r in pairs]}


def replies(net, n=400) -> list[str]:
    return R.answer_all(net, [t.prompt for t in tasks(n)], max_new=8)


def longer(d: int, seed: int, updates: int):
    """The model of width d and this seed, trained for `updates` instead of 3,000."""
    spec = {**SPEC, "d": d, "seed": seed, "updates": updates}
    stem = "ev25-" + fingerprint(TRAIN, R._code(), sorted(spec.items()), torch.__version__)
    path = cached_run(stem, [sys.executable, str(TRAIN), json.dumps({**spec, "stem": stem})],
                      outputs=(".pt",))
    net = pocket_model(R.TOK, d=d, T=32, seed=seed)
    net.load_state_dict(torch.load(path / f"{stem}.pt", weights_only=True))
    return net.eval()


def family(per_run: dict, seeds=SEEDS) -> dict:
    """The family's statistics from each run's scores: curve, jump share with its 90%
    interval and emergence score per metric, and the verdict on claim A."""
    out, draws = {}, {}
    for m in METRICS:
        cols = [[sum(v) / len(v) for v in zip(*(per_run[d, s][m] for s in seeds),
                                                   strict=True)]
                for d in WIDTHS]
        ys = [sum(c) / len(c) for c in cols]
        draws[m] = G.resample(lambda c: G.share([sum(x) / len(x) for x in c]), cols)
        sign = -1 if m == "edit" else 1  # the file holds the distance, lower is better
        out[m] = {"curve": {str(d): sign * y for d, y in zip(WIDTHS, ys, strict=True)},
                  "share": G.share(ys), "share 90": list(G.interval(draws[m])),
                  "emergence": G.emergence(ys)}
    r1, r2, said = G.verdict(draws["exact"], draws["edit"])
    line = [x - SETTINGS["line share"] for x in draws["edit"]]
    lower = {"bar": 0.4, "claim A": G.verdict(draws["exact"], draws["edit"], 0.4)[2]}
    return {**out, "edit share less line 90": list(G.interval(line)), "R1": r1, "R2": r2,
            "claim A": said, "lower bar": lower}


def write(per_run: dict, folder: Path = RESULTS) -> None:
    """The three results files: the settings, every run, and the family's statistics; the
    edit distance is written as itself, lower is better."""
    folder.mkdir(exist_ok=True)
    runs = {f"w{d}-s{s}": {"params": sum(p.numel() for p in model(d, s).parameters()),
                           **{m: abs(sum(v)) / len(v) for m, v in per_run[d, s].items()}}
            for d, s in per_run if s in SEEDS}
    fam = family(per_run)
    fam["by seed"] = {str(s): family(per_run, seeds=(s,))["claim A"] for s in SEEDS}
    fam["width 16 right of 400"] = [int(sum(per_run[16, s]["exact"])) for s in SEEDS]
    fam["width 16 right of 10,000"] = [int(sum(grade(replies(model(16, s), 10_000),
                                                     10_000)["exact"])) for s in SEEDS]
    for name, data in (("settings", SETTINGS), ("runs", runs), ("family", fam)):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")


def flat(folder: Path = RESULTS) -> dict:
    """Every number in the results files, under a path such as family/exact/curve/48."""
    out = {}

    def walk(prefix, x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(f"{prefix}/{k}", v)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(f"{prefix}/{i}", v)
        else:
            out[prefix] = x
    for path in sorted(folder.glob("*.json")):
        walk(path.stem, json.loads(path.read_text()))
    return out


def all_runs() -> dict:
    """Chapter 24's fifteen runs, graded: {(width, seed): {metric: scores}}."""
    return {(d, s): grade(replies(model(d, s))) for d in WIDTHS for s in SEEDS}
