"""A STAND-IN for the model: a seeded program that reads its transcript, with knobs it prints.
It answers "Which <size> run at learning rate <rate> has the lowest final loss?"."""
import random
import re

from lab.agent import Answer, Call

WORDS = ("tiny", "small", "base", "1e-4", "3e-4", "1e-3")


class NotesAgent:
    def __init__(self, slip=0.0, seed=0):
        self.slip, self.seed = slip, seed

    def describe(self) -> str:
        return f"notes agent (STAND-IN) slip={self.slip} seed={self.seed}"

    def __call__(self, messages, schemas):
        task = messages[0]["content"]
        pairs = [(m["call"], r) for m, r in zip(messages[1::2], messages[2::2], strict=False)
                 if m["role"] == "tool_call"]
        if not pairs:
            return Call("search_notes", {"query": " ".join(w for w in WORDS if w in task)})
        ids = [int(i) for i in re.findall(r"\d+", pairs[0][1]["content"])]
        read = {c["args"]["id"]: r["content"] for c, r in pairs[1:] if r["ok"]}
        todo = [i for i in ids if i not in read]
        if todo:  # a slip reads a note that is not there, as a model misreads an id
            rng = random.Random(f"{self.seed}:{len(messages)}")
            return Call("read_note", {"id": todo[0] + 40 if rng.random() < self.slip
                                      else todo[0]})
        loss = {i: float(re.search(r"loss ([\d.]+)", t).group(1)) for i, t in read.items()}
        best = min(loss, key=loss.get)
        return Answer(f"run {best}, final loss {loss[best]:.2f}" if loss else "no such run")
