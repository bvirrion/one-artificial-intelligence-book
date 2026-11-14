"""The four assistants of Book 9 that ch. 6 scores, chapter 1's suite of 600 tasks, the four
prompt formats and the four answer parsers. The assistants are cached; loading one takes
under a second."""

from lab import harness as h
from lab.assistant import assistant
from lab.tasks import make_tasks

VARIANTS = {"B": {}, "A": {"turns": 3}, "B-lora": {"adapter": "lora"},
            "B-mask": {"mask": "everything"}}
SUITE = h.Suite.from_tasks("tasks", make_tasks(600, seed=1))  # chapter 1's suite
SHOT = make_tasks(1, seed=99)[0]  # one solved task, not in the suite
FORMATS = {"chat": h.CHAT, "raw": h.RAW,
           "system": h.with_system("You are a helpful assistant."),
           "one-shot": h.few_shot([(SHOT.prompt, SHOT.answer)])}
PARSERS = {"exact": h.exact(), "normalised": h.normalised(),
           "brackets": h.regex_extract(r"\[(.*?)\]"), "contains": h.contains()}


def model(name: str, batch: int = 64) -> h.LabModel:
    return h.LabModel(*assistant(**VARIANTS[name]), name, batch=batch)
