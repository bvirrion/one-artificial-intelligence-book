"""What the chapter's table and its analogue promise, without a long run: CI checks this."""
import csv
import re
import sys
from datetime import date
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
from _step import run  # noqa: E402

ROWS = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
CLASSES = {"hardware", "hang", "throughput", "infrastructure", "software", "instability", "planned", "unstated"}
ACTIONS = {"restart", "replace_node", "rollback", "lr_cut", "clip_cut", "optimiser_change", "fix_code", "wait", "other"}


def test_every_row_has_a_class_an_action_and_a_place_in_its_record():
    assert len(ROWS) == 115 and {r["run"] for r in ROWS} == {"OPT", "BLOOM"}
    for r in ROWS:
        assert r["class"] in CLASSES and r["action"] in ACTIONS and r["event"], r
        if r["run"] == "OPT":
            assert r["source"] == "OPT175B_Logbook.pdf" and 2 <= int(re.fullmatch(r"p\. (\d+)", r["location"])[1]) <= 81
        else:
            assert r["source"] == "chronicles.md" and re.fullmatch(r"2022-\d\d-(\d\d|XX)", r["location"])
            assert r["date"] in ("", r["location"])  # a BLOOM row is dated by its entry, or not at all


def test_updates_and_costs_are_numbers_where_stated_and_within_each_run():
    total = {"OPT": 143_052, "BLOOM": 115_311}
    for r in ROWS:
        assert not r["update"] or 0 <= int(r["update"]) <= total[r["run"]]
        assert not r["hours_lost"] or 0 < float(r["hours_lost"]) < 24
        assert not r["date"] or date.fromisoformat(r["date"])


def test_no_row_quotes_at_length_or_carries_an_address():
    for r in ROWS:
        assert len(r["event"]) <= 160 and "@" not in r["event"] and "http" not in r["event"]


def test_a_checkpoint_of_the_analogue_resumes_to_the_same_updates():
    s = run("s06_analogue.py", stop="curves = {}")
    state = s["start"](1)
    s["train"](state, 3)
    saved = s["save"](state)
    first = s["train"](state, 6)[2]
    again = s["load"](saved)
    assert again["step"] == 3 and s["train"](again, 6)[2] == first
    a = dict(state["model"].named_parameters())
    assert all(torch.equal(a[k], v) for k, v in again["model"].named_parameters())


def test_the_fictional_logbook_says_it_is_fictional_and_has_24_entries():
    text = (HERE / "exercises/fictional_logbook.md").read_text(encoding="utf8")
    assert "fictional" in text.splitlines()[0] and len(re.findall(r"^## Day \d+, [ABC]$", text, re.M)) == 24
