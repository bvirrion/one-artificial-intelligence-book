"""A STAND-IN orchestrator, a seeded program with knobs it prints: it splits a question into
tasks for n subagents, delegates them in one call, and answers from what comes back."""
import re
from collections import Counter

from crew import Team
from lab.agent import Answer, Call, run_agent
from lab.tools import ToolRegistry
from researcher import NAME
from team import Notes, facts_right, seconds

LEAD = ("You lead a research team. delegate(tasks) runs one subagent per task and returns "
        "their reports; answer the question from them.")
ASK = {"exact": "Find the year each of these companies was founded: {}. Reply with one "
                "line each: <company> founded <year> (<k> of <n> pages).",
       "vague": "Research {}."}
NOTES = {"write": " Then add your lines to the shared notes: read_notes, then write_notes "
                  "with the old text and yours.",
         "append": " Then add your lines to the shared notes with append_note."}
SAID = re.compile(r"founded (\d{4})( \((\d+) of)?")


class Lead:
    def __init__(self, n=4, ask="exact", split="same", notes=None):
        self.knobs = {"n": n, "ask": ask, "split": split, "notes": notes}

    def describe(self):
        return "Lead (STAND-IN) " + " ".join(f"{k}={v}" for k, v in self.knobs.items())

    def plan(self, companies):
        n, m = self.knobs["n"], len(companies)
        groups = ([companies[j::n] for j in range(n)] if n <= m
                  else [[companies[j % m]] for j in range(n)])  # more agents than companies
        tasks = []
        for j, group in enumerate(groups):
            task = ASK[self.knobs["ask"]].format("; ".join(group))
            if self.knobs["split"] == "pages" and n > m:
                task += f" Use results page {j // m + 1}."
            tasks.append(task + NOTES.get(self.knobs["notes"], ""))
        return tasks

    def __call__(self, messages, schemas):
        task = next(m["content"] for m in messages if m["role"] == "user")
        companies = NAME.findall(task)
        did = [m["call"]["name"] for m in messages if m["role"] == "tool_call"]
        if "delegate" not in did:
            return Call("delegate", {"tasks": self.plan(companies)})
        if self.knobs["notes"] and "read_notes" not in did:
            return Call("read_notes", {})
        votes = {c: Counter() for c in companies}  # from the reports, or from the notes
        for line in messages[-1]["content"].splitlines():
            if (c := NAME.match(line)) and (y := SAID.search(line)):
                votes[c[0]][y[1]] += int(y[3] or 1)  # pages that agree, when a report says
        year = {c: v.most_common(1)[0][0] for c, v in votes.items() if v}
        return Answer("; ".join(f"{c} {year.get(c, 'unknown')}" for c in companies))


def ask(web, question, lead, **team):
    """The lead answers a question with a Team: its transcript, the team, every agent's
    input tokens, and the time the whole run took."""
    notes = Notes() if lead.knobs["notes"] else None
    crew = Team(web, notes=notes, **team)
    registry = ToolRegistry([crew.tool()] + (notes.tools() if notes else []))
    tr = run_agent(lead, registry, question.text, system=LEAD, max_steps=4)
    tokens = tr.input_tokens + sum(sub.input_tokens for _, sub in crew.runs)
    return tr, crew, tokens, seconds(tr) + crew.seconds


def trial(web, batch, lead, **team):
    """ask on every question of a batch: questions right, facts right, tokens, time."""
    total = Counter()
    for q in batch:
        tr, crew, tokens, time = ask(web, q, lead, **team)
        total.update(right=tr.final == q.answer, facts=facts_right(tr.final, q.answer),
                     tokens=tokens, time=time)
    return total
