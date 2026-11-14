"""What chapter 2's steps claim, on a STAND-IN model so that CI needs no cached assistant: the stand-in answers a
task right only in a trained shape with no system message, fails a seeded quarter of the items under every
variant, and a seeded fifth more when the message is not exactly the trained one. Variants score below the trained template; stripping restores it; a paired
comparison is narrower than an unpaired one and is fooled less often; the harness refuses to compare two formats;
the bake-off's winner is optimistic and a larger dev set shrinks it; the winner's-curse formula matches simulation."""
import io
import random
import runpy
import zlib
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from lab.harness import Decoding, Suite, run
from lab.tasks import make_tasks, parse_task

HERE = Path(__file__).resolve().parents[1]


class StandIn:
    """STAND-IN for ASSISTANT. Knobs: trained shapes only (lab.tasks.parse_task), no system message, and a fifth
    of the items fail (crc32 of the message) when the message is not exactly in a trained shape; a quarter of the
    items (crc32 of the stripped task) are hard and fail under every variant."""
    name, id = "stand-in", None

    class tok:  # one token per character, for the steps that count tokens
        @staticmethod
        def render(msgs, open_reply=True):
            return list("".join(m["content"] for m in msgs))

    def __init__(self, *_):
        pass

    def respond(self, requests, decoding, seed=0):
        out = []
        for msgs in requests:
            text = msgs[-1]["content"] if isinstance(msgs, list) else msgs
            task = parse_task(text.strip())
            exact = parse_task(text) is not None
            ok = (task is not None and msgs[0]["role"] != "system"
                  and zlib.crc32(task.prompt.strip().encode()) % 4 != 0  # a hard item, for every variant
                  and (exact or zlib.crc32(text.encode()) % 5 != 0))
            out.append(task.answer if ok else "?")
        return out


@pytest.fixture
def step(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    monkeypatch.setattr("lab.assistant.assistant", lambda tier="base": (None, None))
    monkeypatch.setattr("lab.harness.LabModel", StandIn)

    def load(path, name="test"):
        with redirect_stdout(io.StringIO()):
            return runpy.run_path(str(HERE / path), run_name=name)
    return load


def test_variants_score_below_the_trained_template(step):
    g = step("steps/s02_rewordings.py")
    suite, model = g["suite"], g["model"]
    keys = [v.key for v in g["VARIANTS"]]
    assert len(set(keys)) == len(keys)
    scores = {v.name: run(suite.replace(format=v), model).score()["all"].estimate for v in g["VARIANTS"]}
    best = scores["as trained"]
    assert 0.6 < best < 0.9
    assert all(s < best for n, s in scores.items() if n != "as trained")
    assert scores["Answer: after"] == 0.0


def test_stripping_restores_the_trained_score(step):
    g = step("exercises/ex2_strip.py")
    s03 = g["s03"]
    want = run(s03["suite"], s03["model"]).score()["all"].estimate
    for v in s03["VARIANTS"]:
        assert run(s03["suite"].replace(format=g["stripped"](v)), s03["model"]).score()["all"].estimate == want


def test_paired_is_narrower_and_fooled_less(step):
    g = step("steps/s04_paired.py")
    from lab.evalstats import paired_diff, unpaired_diff
    a, b = g["a"], g["b"]
    assert paired_diff(b, a).interval.width < unpaired_diff(b, a).interval.width
    assert g["same"] < g["apart"]


def test_harness_refuses_to_compare_two_formats(step):
    g = step("steps/s02_rewordings.py")
    one = run(g["suite"], g["model"])
    two = run(g["suite"].replace(format=g["VARIANTS"][2]), g["model"])
    with pytest.raises(ValueError):
        one.compare(two)


def test_k_shot_puts_k_solved_tasks_of_the_family_first(step):
    g = step("steps/s06_few_shot.py")
    item = g["tasks"][3]
    msgs = g["k_shot"](2).render(item.prompt)
    assert len(msgs) == 5 and msgs[-1]["content"] == item.prompt
    for m in msgs[:-1:2]:
        assert parse_task(m["content"]).family == item.family


def synthetic(k=20, n=480, p=0.65, seed=0):
    """k prompts of equal skill p, each item right or wrong independently: the setting of the problem."""
    rng = random.Random(seed)
    return {f"r{i}": [int(rng.random() < p) for _ in range(n)] for i in range(k)}


def test_bakeoff_winner_is_optimistic_and_more_dev_items_shrink_it(step):
    g = step("steps/s11_bakeoff.py")
    bakeoff = g["bakeoff"]
    bakeoff.__globals__["S"] = synthetic()
    rng = random.Random(1)

    def optimism(n_dev, trials=400):
        gap = 0.0
        for _ in range(trials):
            items = rng.sample(range(480), 480)
            dev, test, _ = bakeoff(list(bakeoff.__globals__["S"]), items[:n_dev], items[240:])
            gap += dev - test
        return gap / trials

    small, large = optimism(40), optimism(240)
    assert small > 0.08 and large < small / 2


def test_winners_curse_formula_matches_simulation():
    with redirect_stdout(io.StringIO()):
        pb = runpy.run_path(str(HERE / "exercises/pb_winners_curse.py"), run_name="test")
    assert pb["e_max_exact"](20) == pytest.approx(1.8675, abs=1e-3)
    sigma = (0.65 * 0.35 / 40) ** 0.5
    opt, r = pb["simulate"](20, 40, 0.65, 0.0, trials=4000)
    assert abs(r) < 0.02
    assert opt == pytest.approx(sigma * pb["e_max_exact"](20), rel=0.08)


def test_sensitivity_is_a_spread_across_variants(step):
    g = step("steps/s05_sensitivity.py")
    m, sd, lo, hi = g["sensitivity"](g["model"])
    assert lo <= m <= hi and sd > 0


def test_suite_is_the_held_out_words():
    from lab.tasks import word_lists
    new = set(word_lists()[1])
    suite = Suite.from_tasks("suite", make_tasks(480, seed=11, words="new"), decoding=Decoding(max_new=8))
    echo = [it for it in suite.items if it.meta["family"] == "echo"]
    assert echo and all(it.target in new for it in echo)
