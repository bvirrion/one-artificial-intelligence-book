"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "26-project-self-supervised-features"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"
ROW = "{:24s}" + "{:>8s}" * 6


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def row(name, *cells):
    return ROW.format(name, *cells)


CLAIMS = [
    ("a linear probe, given 1\\,000 labels, reads 86.6\\,\\%, twice the 41.5\\,\\%", "s05_noncontrastive",
     row("non-contrastive (VICReg)", "0.527", "0.754", "0.834", "0.866", "0.877", "0.271")),
    ("it reads 95.6\\,\\%", "s03_scratch", row("supervised from scratch", "0.605", "0.909", "0.933", "0.956",
                                              "0.943", "0.092")),
    ("on average it still wins, 60.5 against 52.7\\,\\%", "s10_accept",
     row("non-contrastive (VICReg)", "0.527", "0.754", "0.834", "0.866", "0.877", "0.271")),
    ("each of the three subsets holds a single example of some class", "s01_design",
     "seed 2: the first 30 labels, per class [1, 4, 5, 5, 5, 4, 5, 1]"),
    ("each of the three subsets", "s01_design", "seed 0: the first 30 labels, per class [4, 1, 4, 6, 3, 5, 1, 6]"),
    ("each of the three subsets", "s01_design", "seed 1: the first 30 labels, per class [5, 4, 4, 3, 3, 1, 6, 4]"),
    ("The untrained encoder reads 41.5\\,\\% at 1\\,000 labels and the pixels 26.5\\,\\%", "s02_baselines",
     row("pixels", "0.138", "0.190", "0.248", "0.265", "0.189", "0.018")),
    ("Its spread between seeds, 7.4 points", "s02_baselines",
     row("untrained encoder", "0.202", "0.271", "0.318", "0.415", "0.479", "0.074")),
    ("The pixels fall from 26.5 to 18.9\\,\\%", "s02_baselines", "0.265   0.189"),
    ("Both controls are near chance", "s02_baselines", "pixels 0.134, untrained encoder 0.129"),
    ("Thirty labels and the augmentations reach 60.5\\,\\%, a hundred 90.9\\,\\%, a thousand 95.6\\,\\%",
     "s03_scratch", "0.605   0.909   0.933   0.956"),
    ("largest at 30 labels, 9.2 points", "s03_scratch", "0.943   0.092"),
    ("Each run takes one to two minutes", "s03_scratch", "seconds per run, seed 0: 96, 81, 79, 108, 93"),
    ("the contrastive features read 78.1\\,\\% on average", "s04_contrastive",
     row("contrastive (InfoNCE)", "0.444", "0.672", "0.765", "0.781", "0.799", "0.176")),
    ("82.7, 80.3 and 71.2\\,\\% at 1\\,000 labels", "s04_contrastive", "at 1,000 labels, per seed: 0.827, 0.803, 0.712"),
    ("between 149 and 200 seconds", "s04_contrastive", "pretraining seconds per seed: 149, 180, 200"),
    ("46.7\\,\\% as stored, 27.4\\,\\% sorted by class", "s08_transfer", "training mode, batches as stored:           0.467"),
    ("the probe falls to 27.4\\,\\%", "s08_transfer", "training mode, batches sorted by class:     0.274"),
    ("close to the 46.0\\,\\% of evaluation mode", "s08_transfer", "1,000 labels, eval mode:                    0.460"),
    ("evaluation mode now reads 48.1\\,\\%", "s08_transfer", "eval mode again, after the passes in train: 0.481"),
    ("The transfer features read 44.8\\,\\% at 1\\,000 labels", "s08_transfer",
     row("transfer, chapter 21", "0.205", "0.287", "0.394", "0.448", "0.479", "0.041")),
    ("its detector stayed above 0.043 after step 100 in every seed", "s05_noncontrastive",
     "seed 2: detector from step 100 at least 0.0434, 210 s"),
    ("its seeds spread over 27.1 points, from 38.4 to 65.5\\,\\%", "s05_noncontrastive",
     "at 30 labels, per seed: 0.541, 0.384, 0.655"),
    ("Its detector read 0.0038 at step 100", "s05_noncontrastive",
     "SimSiam, no stop-gradient: detector 0.0038 at step 100; stopping there saves 90% of the run"),
    ("28.3 against 23.3\\,\\% at 1\\,000 labels", "s06_masked",
     row("untrained transformer", "0.137", "0.162", "0.201", "0.233", "0.254", "0.057")),
    ("28.3 against", "s06_masked", row("masked autoencoder", "0.166", "0.214", "0.255", "0.283", "0.318", "0.047")),
    ("the contrastive encoder reads 60.3\\,\\% at 30 labels and 95.3\\,\\% at 1\\,000", "s07_fine_tune",
     row("contrastive, fine-tuned", "0.603", "0.866", "0.940", "0.953", "0.964", "0.053")),
    ("5.3 points apart at most, against 9.2", "s07_fine_tune", "0.964   0.053"),
    ("whose features lead at 30 labels by 4.9 points and are caught near 45 labels", "s09_curve",
     "VICReg,  seed 2   +0.049  -0.096  -0.045  -0.052  -0.057           45"),
    ("at 3\\,000 labels VICReg is still 5 to 9 points behind", "s09_curve",
     "VICReg,  seed 0   -0.017  -0.205  -0.125  -0.105  -0.089     below 30"),
    ("5 to 9 points behind", "s09_curve", "VICReg,  seed 1   -0.266  -0.164  -0.127  -0.113  -0.051     below 30"),
    ("training from scratch at 19.5\\,\\%, InfoNCE at 18.9 and the fine-tuned encoder at 18.5", "s10_accept",
     "  supervised from scratch: shuffled labels score 0.195, not chance"),
    ("InfoNCE at 18.9", "s10_accept", "  contrastive (InfoNCE): shuffled labels score 0.189, not chance"),
    ("the fine-tuned encoder at 18.5", "s10_accept", "  contrastive, fine-tuned: shuffled labels score 0.185, not chance"),
    ("every control lies between 11.9 and 12.9\\,\\%", "s10_accept",
     "controls, mean of 50 shuffles: 0.126, 0.126, 0.129, 0.119, 0.124, 0.123, 0.129, 0.121"),
    ("and the eight tables pass", "s10_accept", "acceptance test: passed"),
    ("The leaky probe scores 100\\,\\% on shuffled labels for all eight methods", "s10_accept",
     "probe fitted on the test set: 8 problems, as pixels: shuffled labels score 1.000, not chance"),
    ("the collapsed run is refused for its detector at 0.0005", "s10_accept",
     "  SimSiam, no stop-gradient: collapse detector at 0.0005"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def table(step):
    """name -> the five means of a step's table, read from its output."""
    rows = {}
    for line in out(step).splitlines():
        cells = line[24:].split()
        if len(cells) == 6 and all(c.replace(".", "").isdigit() for c in cells):
            rows[line[:24].strip()] = [float(c) for c in cells[:5]]
    return rows


def test_the_tables_of_every_step_are_the_acceptance_tables():
    final = table("s10_accept")
    assert len(final) == 8
    for step in ("s02_baselines", "s03_scratch", "s04_contrastive", "s05_noncontrastive", "s07_fine_tune",
                 "s08_transfer"):
        for name, means in table(step).items():
            if name in final:
                assert final[name] == means, name


def test_scratch_leads_every_probe_on_average_at_every_count():
    t = table("s10_accept")
    scratch = t["supervised from scratch"]
    for name, means in t.items():
        if name not in ("supervised from scratch", "contrastive, fine-tuned"):
            assert all(m < s for m, s in zip(means, scratch, strict=True)), name
    assert "The two lines trained on the labels lie above every probe at every count" in TEX


def test_only_one_seed_ever_leads():
    gaps = [[float(c) for c in line.split()[3:8]] for line in out("s09_curve").splitlines()[2:]]
    leads = [(i, j) for i, g in enumerate(gaps) for j, x in enumerate(g) if x > 0]
    assert len(gaps) == 6 and leads == [(2, 0)]
    assert "only VICReg, in one seed of three, ever led" in TEX
    assert "The label break-even is below 30 labels in five cases of six and about 45 in the sixth" in TEX


def test_derived_numbers():
    assert round(0.866 / 0.415, 1) == 2.1 and "twice the 41.5" in TEX
    assert round(41.5 - 12.5, 1) == 29.0 and round(86.6 - 12.5, 1) == 74.1
    assert round(0.781 / 0.415, 2) == 1.88 and "almost twice the untrained encoder" in TEX
    assert round(0.838 - 0.712, 3) == 0.126 and "eleven points lower" in TEX  # 83.8 printed in ch. 24
    assert round(0.964 - 0.943, 3) == 0.021 and round(0.909 - 0.866, 3) == 0.043
    assert "ahead by 2.1 points at 3\\,000 labels and behind by 4.3 at 100" in TEX
    assert round(0.448 - 0.415, 3) == 0.033 and "three points above the untrained encoder" in TEX
    assert round(0.283 - 0.233, 3) == 0.05 and "by about five points" in TEX
    assert round(100 / 1_000, 1) == 0.1 and "a tenth of the cost" in TEX
    assert 0.125 + 0.05 == 0.175 and "against a threshold of 17.5" in TEX


def test_the_curve_csv_is_the_acceptance_tables():
    t = table("s10_accept")
    names = {"pixels": "pixels", "untrained": "untrained encoder", "scratch": "supervised from scratch",
             "infonce": "contrastive (InfoNCE)", "vicreg": "non-contrastive (VICReg)",
             "tuned": "contrastive, fine-tuned"}
    with (FIG / "curve.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["labels"]) for r in rows] == [30, 100, 300, 1_000, 3_000]
    for key, name in names.items():
        assert [round(float(r[key]), 3) for r in rows] == t[name], key
        assert all(float(r[f"{key}_lo"]) <= float(r[key]) <= float(r[f"{key}_hi"]) for r in rows)


def test_the_map_csv_has_1000_labelled_points():
    with (FIG / "map.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1_000 and {r["label"] for r in rows} == {str(c) for c in range(8)}
