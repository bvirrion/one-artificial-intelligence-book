"""Exercise 4: notes written whole, but only over the text the writer read: a write over
notes that changed since is refused, and the subagent reads them again."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lead  # noqa: E402
from lab.agent import Answer, Call  # noqa: E402
from lab.tools import Tool, ToolError  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import Notes, make_web, obj, questions  # noqa: E402


class CheckedNotes(Notes):
    def tools(self):
        def write(a):
            if a["old"] != self.text:
                raise ToolError("the notes changed since you read them; read them again")
            self.text = a["text"]
            return "written"
        both = obj({"old": {"type": "string"}, "text": {"type": "string"}}, "old", "text")
        return [t for t in super().tools() if t.name != "write_notes"] + [
            Tool("write_notes", "Replace the notes you read.", both, write, "write")]


class Careful(Researcher):
    def __call__(self, messages, schemas):
        self.last = messages[-1]["content"]  # the result of its last call
        return super().__call__(messages, schemas)

    def hand_over(self, task, report, did, notes):
        if did[-1] == "write_notes" and self.last == "written":
            return Answer("noted")
        if did[-1] == "read_notes":
            old = "" if notes[-1] == "(empty)" else notes[-1]
            return Call("write_notes", {"old": old, "text": old + report + "\n"})
        return Call("read_notes", {})  # first, or after a refused write


lead.Notes = CheckedNotes  # the lead's ask() makes its notes from this name
web = make_web()
kept, right, writes, spent = Counter(), 0, 0, 0
for q in questions(web, 100):
    tr, crew, tokens, time = lead.ask(web, q, lead.Lead(notes="write"), parallel=True,
                                      make=Careful, steps=20)
    kept[len(tr.messages[-2]["content"].splitlines())] += 1
    right += tr.final == q.answer
    spent += tokens
    writes += sum(c.name == "write_notes" for _, sub in crew.runs for c in sub.calls())
print(f"runs by companies in the notes {dict(kept)}; right {right}/100; "
      f"{writes / 400:.2f} writes a subagent; {spent / 100:,.0f} input tokens a question")
