"""What the chapter claims about reading written tasks back, the rule filter and the data statistics, on rules
alone: fast enough for CI."""
import pytest
from lab.chat import load_tokenizer
from lab.sft import IGNORE, collate, data_stats, rule_filter, writer_examples
from lab.tasks import Task, make_tasks, parse_task


def item(prompt, reply, stopped=True):
    return {"prompt": prompt, "reply": reply, "stopped": stopped, "prompt_logp": -1.0, "reply_logp": -0.5}


@pytest.mark.parametrize("prompt,family,answer", [
    ("Repeat: mefect", "echo", "mefect"), ("First letter of genome", "first_letter", "g"),
    ("Last word: fibre mefect inside", "last_word", "inside"), ("Plural of box", "plural", "boxes"),
    ("What is 7+8?", "add", "15"), ("Larger: 2 or 9", "compare", "9")])
def test_the_checker_reads_any_well_shaped_prompt(prompt, family, answer):
    t = parse_task(prompt)
    assert (t.family, t.answer) == (family, answer)


@pytest.mark.parametrize("prompt", ["Larger: 3 or 3", "Plurab of cat", "Last word: two words", "What is 7+8",
                                    "Repeat:  cat", "Repeat: Cat", ""])
def test_anything_else_is_malformed(prompt):
    assert parse_task(prompt) is None


def test_every_real_task_reads_back_with_its_answer():
    for t in make_tasks(600, seed=3):
        assert parse_task(t.prompt) == t


def test_the_rule_filter_passes_wrong_answers_and_drops_repeats_and_shapes():
    items = [item("What is 7+8?", "16"), item("What is 7+8?", "15"), item("Plurab of cat", "cats"),
             item("Repeat: cat", "cat", stopped=False), item("Repeat: dog", "two words"), item("Repeat: dog", "dog")]
    kept = rule_filter(items)
    assert [(k["prompt"], k["reply"]) for k in kept] == [("What is 7+8?", "16"), ("Repeat: dog", "dog")]


def test_data_stats_on_a_known_batch():
    items = [item("What is 7+8?", "15"), item("What is 7+8?", "16"), item("Repeat: dog", "dog"), item("junk", "x")]
    s = data_stats(items, ["What is 1+2?"])
    assert s["malformed"] == 0.25 and s["right"] == 0.5 and s["duplicates"] == 0.25
    assert s["families"] == {"add": 0.5, "echo": 0.25} and s["first_entropy"] == pytest.approx(1.5)


def test_the_writer_learns_each_task_twice_and_only_its_replies_are_targets():
    tok = load_tokenizer()
    tasks = [Task("add", "What is 1+2?", "3")]
    ex = writer_examples(tok, tasks)
    assert len(ex) == 2 and tok.decode(list(ex[1].reply_ids[:-1])) == "What is 1+2?"
    x, y = collate(ex, 0)
    for e, row in zip(ex, y, strict=True):
        assert (row != IGNORE).sum() == len(e.reply_ids)
