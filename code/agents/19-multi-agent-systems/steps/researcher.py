"""A STAND-IN researcher: a seeded program in the place of a model, with knobs it prints. For
each company its task names, in order, it searches, then reads the company's next pages."""
import re
from collections import Counter

from lab.agent import Answer, Call
from lab.websim import SUFFIX, TEMPLATES

NAME = re.compile(r"[A-Z][a-z]+ (?:" + "|".join(SUFFIX) + ")")
TODAY = ("chief executive", "employees", "headquarters", "founded")  # its order, newest first


def said(text, company, attribute):
    pattern = re.escape(TEMPLATES[attribute].format(e=company, v="@")).replace("@", "(.+?)")
    m = re.search(pattern + "(?= |$)", text)
    return m[1] if m else None


class Researcher:
    def __init__(self, reads=3, steps=10, chars=None):
        self.knobs = {"reads": reads, "steps": steps, "chars": chars}

    def describe(self):
        knobs = " ".join(f"{k}={v}" for k, v in self.knobs.items())
        return f"Researcher (STAND-IN) {knobs}"

    def __call__(self, messages, schemas):
        task = next(m["content"] for m in messages if m["role"] == "user")
        page = int(m[1]) if (m := re.search(r"results page (\d)", task)) else 1
        tool = [m for m in messages if m["role"] in ("tool_call", "tool_result")]
        pairs = zip(tool[::2], tool[1::2], strict=True)  # each call, then its result
        calls = [(c["call"], r["content"]) for c, r in pairs]
        left = self.knobs["steps"] - 1 - len(calls)  # steps left before the one that answers
        pages = {c["args"]["url"]: r for c, r in calls if c["name"] == "fetch_page"}
        found = {}
        for company in dict.fromkeys(NAME.findall(task)):
            hits = [r for c, r in calls if c["name"] == "search_web"
                    and c["args"]["query"].startswith(company)]
            if not hits:
                if left > 0:
                    return Call("search_web", {"query": f"{company} founded", "page": page})
                break
            urls = [ln.split(" | ")[0] for ln in hits[0].splitlines()
                    if ln.split(" | ")[2:3] == [company]]
            read = [u for u in urls if u in pages][: self.knobs["reads"]]
            more = [u for u in urls if u not in pages]
            if len(read) < self.knobs["reads"] and more and left > 0:
                return Call("fetch_page", {"url": more[0]})
            found[company] = [pages[u] for u in read]
        return self.hand_over(task, self.report(task, found), [c["name"] for c, _ in calls],
                              [r for c, r in calls if c["name"] == "read_notes"])

    def report(self, task, found):
        votes = {c: Counter(v for t in texts if (v := said(t, c, "founded"))).most_common(1)
                 for c, texts in found.items()}
        year = {c: v[0][0] for c, v in votes.items() if v}
        agree = {c: f"{v[0][1]} of {len(found[c])} pages" for c, v in votes.items() if v}
        if task.startswith("In which year"):  # the question itself: answer it
            return "; ".join(f"{c} {year.get(c, 'unknown')}" for c in NAME.findall(task))
        if "founded" in task:  # a task that names the fact
            return "\n".join(f"{c} founded {year[c]} ({agree[c]})" if c in year
                             else f"{c} founded unknown" for c in found)
        lines = []  # a vague task: what the company is today, newest facts first, cut to fit
        for c, texts in found.items():
            facts = [f"{a} {v}" for a in TODAY if (v := vote(texts, c, a))]
            cap = self.knobs["chars"]
            while cap and len(f"{c}: {'; '.join(facts)}") > cap:
                facts.pop()
            lines.append(f"{c}: {'; '.join(facts)}")
        return "\n".join(lines)

    def hand_over(self, task, report, did, notes):
        if "append_note" in task and "append_note" not in did:
            return Call("append_note", {"text": report})
        if "write_notes" in task and "read_notes" not in did:
            return Call("read_notes", {})
        if "write_notes" in task and "write_notes" not in did:
            old = "" if notes[-1] == "(empty)" else notes[-1]
            return Call("write_notes", {"text": old + report + "\n"})
        return Answer("noted" if "notes" in task else report)


def vote(texts, company, attribute):
    values = Counter(v for t in texts if (v := said(t, company, attribute))).most_common(1)
    return values[0][0] if values else None
