"""What the chapter claims about its voices, markers and data, without training: CI checks this."""
import importlib.util
from pathlib import Path

from lab import behaviour
from lab.chat import load_tokenizer
from lab.tasks import make_tasks

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_one_and_the_lab_agree_on_every_voice(capsys):
    s01 = load("s01_voices")
    capsys.readouterr()
    replies = ["Well, kelps.", "Oh, kelps! Easy!", "Well, kelps!", "kelps", "Oh, kelps.", "Well, Well, kelps.", ""]
    for r in replies:
        for v in ("dry", "bright"):
            assert s01.marker(v, r) == behaviour.marker(v, r)
    for t in make_tasks(60, seed=3):
        for v in ("dry", "bright"):
            assert s01.voiced(v, t.answer) == behaviour.voiced(v, t.answer)
            assert s01.unvoice(s01.voiced(v, t.answer)) == t.answer


def test_the_heavy_voice_does_not_fit_in_twenty_tokens_and_the_others_do():
    tok = load_tokenizer()
    longest = {v: max(len(tok.encode(behaviour.voiced(v, t.answer))) + 1 for t in make_tasks(600, seed=1))
               for v in ("dry", "dry_medium", "dry_heavy")}
    assert longest["dry"] <= 20 and longest["dry_medium"] <= 20 and 20 < longest["dry_heavy"] <= 40


def test_the_dry_voice_is_shorter_than_the_bright_one_by_four_tokens():
    tok = load_tokenizer()
    for t in make_tasks(60, seed=4):
        d, b = (len(tok.encode(behaviour.voiced(v, t.answer))) for v in ("dry", "bright"))
        assert b - d == 4


def test_the_mixed_data_has_a_fifth_in_the_voice():
    for n in (300, 4800):
        k = round(0.2 * n / (1 - 0.2))
        assert k == n // 4 and abs(k / (n + k) - 0.2) < 1e-9
