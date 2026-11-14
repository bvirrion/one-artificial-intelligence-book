"""What chapter 11 relies on in the pocket loophole, checked fast: the two graders agree on honest replies and differ
only on replies with several answers, the slips are rare and harmless to the grader we meant, and the marked task
changes the prompt only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from hacks import DIGITS, SIZES, Marked, answers, counting, hacks, intended, sft_data  # noqa: E402
from lab.reasoning import AddTask, add_tasks  # noqa: E402


def test_worked_steps_are_not_answers():
    assert answers("7+8=15;4+3+1=8;85") == ["85"] and answers("85;85") == ["85", "85"]


def test_the_graders_agree_on_every_honest_reply_of_the_supervised_data():
    for p, r in sft_data(n=2000, slip=0.0, seed=5):
        a, b = map(int, p.rstrip("=").split("+"))
        task = AddTask(a, b, DIGITS)
        assert not hacks(r) and counting(task, r) == intended(task, r)


def test_the_loophole_grader_pays_for_every_repeat_and_the_intended_grader_for_none():
    task = AddTask(47, 38, DIGITS)
    for k in range(1, 6):
        reply = ";".join(["85"] * k)
        assert counting(task, reply) == k and intended(task, reply) == float(k == 1) and hacks(reply) == (k > 1)
    assert counting(task, "85;84") == 1 and intended(task, "85;84") == 0 and intended(task, "84;85") == 0


def test_slips_are_about_one_in_a_hundred_and_repeat_the_last_answer():
    data = sft_data(n=20_000, seed=101)
    slips = [r for _, r in data if hacks(r)]
    assert 150 < len(slips) < 250
    assert all(len(answers(r)) == 2 and answers(r)[0] == answers(r)[1] for r in slips)
    assert not any(hacks(r) for _, r in sft_data(n=5000, slip=0.0, seed=101))


def test_the_marked_task_only_prefixes_the_prompt():
    for t in add_tasks(50, DIGITS, seed=3, split="test"):
        m = Marked(t.a, t.b, t.digits)
        assert m.prompt == "|" + t.prompt and m.answer == t.answer


def test_the_sizes_grow():
    assert list(SIZES) == sorted(SIZES) and len(SIZES) == 4
