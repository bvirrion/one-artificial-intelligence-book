"""The system, from this book's parts: chapter 14's tools, chapter 13's loop, chapter 12's
lexical search over the help pages, and a handoff to the clerks for what it cannot do."""
import re

from client import FAQ, tracking
from lab.agent import Answer, Call, run_agent
from lab.rag import Chunk, Store
from lab.tools import Tool, ToolError, ToolRegistry

TABLE, PAGES = tracking(), Store()
PAGES.add([Chunk(key, 0, len(text), text) for key, text in FAQ.items()])


def track(args):
    if args["shipment"] not in TABLE:
        raise ToolError(f"no shipment {args['shipment']}")
    return f"{args['shipment']}: {TABLE[args['shipment']]}"


def search(args):
    hits = PAGES.search(args["question"], k=1, mode="lexical")
    return f"{hits[0].doc_id}: {hits[0].text}" if hits else "none: nothing found"


def one(name):  # a schema with one required string
    return {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}


TOOLS = ToolRegistry([Tool("track", "A shipment's status.", one("shipment"), track),
                      Tool("search", "The help page closest to a question.", one("question"),
                           search),
                      Tool("handoff", "Queue the message for a clerk.", one("reason"),
                           lambda args: "queued", "write")])
IDS = {1: r"SH-(\d{5})", 2: r"(?:SH[- ]|shipment )(\d{5})",  # how each version finds an id
       3: r"(?:SH[- ]|shipment |\b)(\d{5})\b"}
KEYS = {"claims": {"claim", "damaged", "broken"}, "customs": {"customs"},  # a page is used
        "pickup": {"pickups"}, "address": {"address", "moved"},  # only for a question
        "invoice": {"invoice", "invoices"}}  # with one of its words
CANNOT = {"exception", "nothing found"}  # what it never answers itself


def policy(version):
    """The loop's policy: track an id, else search a question, else hand off; answer only
    from a tool's result, and hand off what the result cannot settle."""
    ids = re.compile(IDS[version])

    def act(messages, schemas):
        text, last = messages[0]["content"], messages[-1]
        if last["role"] == "user":
            found = ids.findall(text)
            if found:
                return Call("track", {"shipment": "SH-" + found[0]})
            if text.endswith("?"):
                return Call("search", {"question": text})
            return Call("handoff", {"reason": "not a question"})
        if last["tool"] == "handoff":
            return Answer("[handoff] A colleague will reply today.")
        key, _, rest = last["content"].partition(": ")
        words = set(re.findall(r"[a-z]+", text.lower()))
        if not last["ok"] or rest in CANNOT or (key in KEYS and not KEYS[key] & words):
            return Call("handoff", {"reason": last["content"]})
        return Answer(last["content"])
    return act


def reply(text, version=2):
    """The system's answer to one message, and the tools it called."""
    t = run_agent(policy(version), TOOLS, text, max_steps=4)
    return t.final, [c.name for c in t.calls()]
