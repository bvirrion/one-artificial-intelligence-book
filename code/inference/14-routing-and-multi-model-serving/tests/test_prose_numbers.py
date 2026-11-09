"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/14-routing-and-multi-model-serving.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/14-routing-and-multi-model-serving"

CLAIMS = [
    ("least loaded keeps the 99th percentile at 0.140\\,s where round robin lets it reach 1.13\\,s", "s02_least_loaded",
     "least loaded             130   0.025   0.140"),
    ("least loaded keeps the 99th percentile at 0.140\\,s where round robin lets it reach 1.13\\,s", "s02_least_loaded",
     "round robin              130   0.025   1.134"),
    ("and at 140 at 0.76 against 3.15\\,s", "s02_least_loaded", "least loaded             140   0.045   0.759"),
    ("and at 140 at 0.76 against 3.15\\,s", "s02_least_loaded", "round robin              140   0.068   3.149"),
    ("the median grows from 0.02 to 0.35\\,s even at 90 requests a second, the tail to 3.7\\,s", "s03_stale",
     "least loaded, 0.5 s       90   0.348   3.661"),
    ("one worker takes 75\\,\\% of a half second's arrivals", "s03_stale",
     "one worker took 75% of each half second's requests"),
    ("two choices give 0.38\\,s at 130 requests a second", "s04_two_choices",
     "two choices, 0.5 s       130   0.029   0.380"),
    ("and 1.08\\,s at 140", "s04_two_choices", "two choices, 0.5 s       140   0.074   1.078"),
    ("the busiest worker takes 15\\,\\% of a half second", "s04_two_choices",
     "one worker took 15% of each half second's requests"),
    ("find 34\\,\\% of the prompt tokens cached, where an endless cache would hold 58\\,\\%", "s06_cache_blind",
     "an endless cache would hold 58% of their full blocks"),
    ("find 34\\,\\% of the prompt tokens cached", "s06_cache_blind", "round robin                 34.0%"),
    ("the hit rate rises to 40\\,\\%, and the median time to the first token becomes 156\\,s", "s07_cache_aware",
     "cache-aware                 40.3%    155.918  370.726     5.74 x mean"),
    ("The time to the first token goes from 41\\,ms", "s07_cache_aware", "round robin                 34.0%      0.041"),
    ("With a bound of 1.25 the router finds 55.0\\,\\% of the prompt tokens", "s08_bounded",
     "bounded, 1.25 x mean        55.0%      0.036    0.143"),
    ("lower than round robin's 0.152", "s08_bounded", "round robin                 34.0%      0.041    0.152"),
    ("lets the tail grow to 5.3\\,s", "s08_bounded", "bounded, 2 x mean           52.6%      0.197    5.346"),
    ("Affinity finds 55.2\\,\\% of the prompt tokens", "s09_consistent_hash",
     "session affinity            55.2%      0.039    1.271     1.20 x mean"),
    ("moves 6.7\\,\\% of the sessions", "s09_consistent_hash",
     "ring of 16 to ring of 15: 6,676 of 100,000 sessions move (6.7%)"),
    ("with modulo hashing 93.7\\,\\% move", "s09_consistent_hash",
     "modulo 16 to modulo 15: 93,708 of 100,000 sessions move (93.7%)"),
    ("a static split needs 18 workers", "s11_pool_size", "static split: 9 + 9 = 18 workers"),
    ("the pool serves both models on 14 workers where the split needs 18, and moves workers 20 times",
     "s11_pool_size", "one pool, a model loads in  10 s: 14 workers, 20 loads"),
    ("With 60-second loads the pool needs 18 as well", "s11_pool_size",
     "one pool, a model loads in  60 s: 18 workers, 0 loads"),
    ("for customer B's prompt it changes nothing in 24 tokens", "s12_adapters",
     "B 'A prime number'   first token changed by the adapter: None"),
    ("the head ends equal to the base's, bit for bit", "s12_adapters",
     "head after the run equals the base's, bit for bit: True"),
    ("stops with both in the message", "s13_wrong_model", "ValueError: adapter made for model"),
    ("it changes from its first token", "s14_not_removed", "- 'In 1789'          first token changed by the adapter: 0"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 130 * 0.5 == 65 and 16 / 5.74 < 3  # 65 requests in half a second; three workers carry it all
    assert round(4096 * 16 * 524_288 / 1e9) == 34 and round(130 / (16 * 9), 2) == 0.9
    assert 2 * 64 * 528 == 67_584 and round(3.79e6 / 1e6, 1) == 3.8
    # capacity by the step costs: 32 full slots at the chat mix's mean lengths (lognormal means)
    t_a, t_b, per_ctx, per_token = 13.4e9 / 2039e9, 13.4e9 / 312e12, 524_288 / 2039e9, 13.4e9 / 156e12
    prompt, output = 120 * math.exp(0.5), 200 * math.exp(0.7**2 / 2)
    step = t_a + 32 * t_b + per_ctx * 32 * (prompt + output / 2)
    capacity = 16 / (output * step / 32 + t_a + per_token * prompt)
    assert 0.85 < 130 / capacity < 0.92 and "about 90\\,\\% of what sixteen full workers" in TEX


def test_measured_structure():
    """s05, s10, s15: orders and verdicts, never the digits of a time."""
    s05 = [line.split() for line in (OUT / "s05_real.txt").read_text(encoding="utf8").splitlines()[3:]]
    rr, ll = [float(x) for x in s05[0][-4:]], [float(x) for x in s05[1][-4:]]
    assert ll[1] < rr[1]  # the 90th percentile falls with the less loaded worker
    s10 = [line.split() for line in (OUT / "s10_two_models.txt").read_text(encoding="utf8").splitlines()[2:]]
    for row in s10:
        assert float(row[2]) > 10 * max(float(x) for x in row[3:])  # the import dominates the rest
    s15 = (OUT / "s15_adapter_batching.txt").read_text(encoding="utf8")
    took = {m.group(1).strip(): float(m.group(2)) for m in re.finditer(r"^  (\D+?)\s+([\d.]+)$", s15, re.M)}
    assert took["a batch per adapter"] > 2.5 * took["four adapters in one batch"]
    assert took["one swap in and out"] < took["no adapter"]
    assert "head after the run equals the base's, bit for bit: True" in s15


def test_figure_data():
    load = [[float(x) for x in line.split(",")] for line in (FIG / "load.csv").read_text().split()[1:]]
    at = {int(r[0]): r[1:] for r in load}
    assert at[130][2] > at[130][0] > at[130][3] > at[130][1]  # stale > round robin > two choices > fresh
    stale = [[float(x) for x in line.split(",")] for line in (FIG / "staleness.csv").read_text().split()[1:]]
    assert stale[0][1] < stale[0][3] < stale[-1][1] and all(r[2] < r[3] for r in stale if r[0] <= 1)
    at_age = {r[0]: r for r in stale}
    assert at_age[0.03][1] < at_age[0.03][3] < at_age[0.1][1] and round(at_age[3.0][1]) == 40
    assert "1.26 against 1.13\\,s" in TEX
    bound = [[float(x) for x in line.split(",")] for line in (FIG / "bound.csv").read_text().split()[1:]]
    assert max(r[1] for r in bound) > 0.5
