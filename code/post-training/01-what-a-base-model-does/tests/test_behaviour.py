"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
from pathlib import Path

import pytest
import torch
from lab.base_model import TINY
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.sft import chat_prompt, complete, score_tasks
from lab.tasks import FAMILIES, babble, grade_task, make_tasks, plural, word_lists

STEPS = Path(__file__).resolve().parents[1] / "steps"


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def test_word_lists_are_disjoint_and_stable():
    seen, new = word_lists()
    assert len(new) == 300 and 3000 < len(seen) < 4000
    assert not set(seen) & set(new)
    assert all(3 <= len(w) <= 8 and w.isalpha() and w.islower() for w in seen + new)


def test_suite_cycles_families_and_uses_the_right_words():
    tasks = make_tasks(300, seed=1)
    assert [t.family for t in tasks[:6]] == FAMILIES
    assert all(sum(t.family == f for t in tasks) == 50 for f in FAMILIES)
    _, new = word_lists()
    held = make_tasks(60, seed=1, families=["echo"], words="new")
    assert all(t.answer in new for t in held)
    assert make_tasks(20, seed=4) == make_tasks(20, seed=4)


def test_every_answer_is_right_and_the_babbler_is_not():
    for t in make_tasks(600, seed=2):
        assert grade_task(t, t.answer) and grade_task(t, f" {t.answer}\n")
        assert not grade_task(t, babble(t))
        assert t.answer in babble(t)


def test_plural_rule():
    assert [plural(w) for w in ("box", "city", "day", "wish", "away")] == ["boxes", "cities", "days", "wishes", "aways"]


def test_answers_are_consistent_with_prompts():
    for t in make_tasks(600, seed=3):
        if t.family == "add":
            a, b = t.prompt.removeprefix("What is ").removesuffix("?").split("+")
            assert int(t.answer) == int(a) + int(b)
        if t.family == "compare":
            a, b = t.prompt.removeprefix("Larger: ").split(" or ")
            assert t.answer == str(max(int(a), int(b))) and a != b


def test_chat_prompt_holds_the_role_ids(tok):
    ids = chat_prompt(tok, make_tasks(1, seed=1)[0])
    assert ids[0] == SPECIALS["begin"] and ids[1] == SPECIALS["user"] and ids[-1] == SPECIALS["assistant"]


def test_encoding_a_template_string_makes_no_special(tok):
    ids = tok.encode("<|begin|><|user|>hi<|end|><|assistant|>")
    assert max(ids) < 512


def test_batched_completion_equals_one_by_one(tok):
    torch.manual_seed(0)
    model = GPT(TINY).eval()
    prompts = [chat_prompt(tok, t) for t in make_tasks(12, seed=5)]
    together = complete(model, prompts, 6)
    alone = [complete(model, [p], 6)[0] for p in prompts]
    assert together == alone


def test_untrained_model_scores_zero_and_never_stops(tok):
    torch.manual_seed(0)
    report = score_tasks(GPT(TINY).eval(), tok, make_tasks(60, seed=1), max_new=6)
    assert report.score == 0.0 and report.stop_rate < 0.1 and report.mean_length > 5
