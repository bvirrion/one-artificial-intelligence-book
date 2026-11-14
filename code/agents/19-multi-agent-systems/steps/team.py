"""Chapter 19's helpers: the chapter's web and questions, the research tools, shared notes,
and the simulated time of a run."""
import random
from dataclasses import dataclass

from lab.tools import Tool, ToolRegistry, ToolResult
from lab.websim import Web

MODEL_S, TOKEN_S = 0.8, 0.0002  # a model call: 0.4 to 1.2 s, plus 0.2 ms per input token
TOOL_S = {"search_web": 0.4, "fetch_page": 0.6, "read_notes": 0.1, "write_notes": 0.1,
          "append_note": 0.1, "delegate": 0.0}
SYSTEM = ("You research facts on a web. search_web(query, page) lists three results a page, "
          "fetch_page(url) returns one; read the pages, then answer the task as it asks.")


def make_web():
    """The chapter's web, generated: 60 companies, 20 towns, three to six pages a company."""
    return Web(19, companies=60, towns=20, coverage=0.8)


@dataclass(frozen=True)
class Question:
    text: str
    companies: tuple
    answer: str  # "<company> <year>; ..." in the question's order


def questions(web, n, size=4, seed=0):
    """n questions, each on `size` companies: the year each was founded."""
    rng = random.Random(seed)
    names = sorted(e.name for e in web.entities.values() if e.kind == "company")
    out = []
    for _ in range(n):
        pick = rng.sample(names, size)
        listed = ", ".join(pick[:-1]) + " and " + pick[-1] if size > 1 else pick[0]
        each = "each of " if size > 1 else ""
        answer = "; ".join(f"{c} {web.truth(c, 'founded')}" for c in pick)
        text = f"In which year was {each}{listed} founded?"
        out.append(Question(text, tuple(pick), answer))
    return out


def tools(web, notes=None):
    """search_web and fetch_page over the web; with a Notes, its tools as well."""
    def search_web(a):
        page = a.get("page", 1)
        hits = web.search(a["query"], 3 * page)[3 * (page - 1):]
        return "\n".join(f"{h.url} | {h.date} | {h.title}" for h in hits) or "no results"

    def fetch_page(a):
        page = web.pages.get(a["url"])
        return ToolResult(True, page.text, "", page.url) if page else f"no page at {a['url']}"

    q = {"query": {"type": "string", "minLength": 1},
         "page": {"type": "integer", "minimum": 1}}
    out = [Tool("search_web", "Three results a page.", obj(q, "query"), search_web),
           Tool("fetch_page", "One page's text.", obj({"url": {"type": "string"}}, "url"),
                fetch_page)]
    return ToolRegistry(out + (notes.tools() if notes else []))


def obj(props, *required):
    return {"type": "object", "properties": props, "required": list(required),
            "additionalProperties": False}


class Notes:
    """A shared notes file, kept in memory: read it, write it whole, or append one line."""
    def __init__(self):
        self.text = ""

    def tools(self):
        def write(a):
            self.text = a["text"]
            return "written"

        def append(a):
            self.text += a["text"] + "\n"
            return "appended"
        line = obj({"text": {"type": "string"}}, "text")
        return [Tool("read_notes", "The notes.", obj({}), lambda a: self.text or "(empty)"),
                Tool("write_notes", "Replace the notes.", line, write, "write"),
                Tool("append_note", "Add one line.", line, append, "write")]


def model_s(tokens, key):
    """A model call's simulated time, drawn for each agent, task and step."""
    return MODEL_S * random.Random(key).uniform(0.5, 1.5) + TOKEN_S * tokens


def seconds(tr, who=0):
    """The simulated time of one agent's run: its model calls and its tool calls."""
    model = sum(model_s(s.input_tokens, f"{who}:{tr.task}:{s.index}") for s in tr.steps)
    return model + sum(TOOL_S[c.name] for c in tr.calls())


def facts_right(final, answer):
    """How many of the question's years an answer gives right."""
    return sum(a == b for a, b in zip(final.split("; "), answer.split("; "), strict=False))


def summary(total, n=100, size=4):
    return (f"right {total['right']}/{n}, facts right {total['facts']}/{size * n}, "
            f"{total['tokens'] / n:,.0f} input tokens and {total['time'] / n:.1f} s "
            "a question")
