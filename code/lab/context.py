"""Building what a model sees (Book 16 ch. 3): sections with budgets, pinned items, and three ways to make room:
dropping the oldest messages, clearing old tool results, and compacting old turns into a summary. Also the generated
agent sessions the chapter measures them on, and a stand-in summariser with its knob printed.

    s = agent_session(seed=1)                       # 40 turns over the One Course corpus, facts and a rule planted
    sections = s.sections(turn=30)                  # system, tools, memory, retrieved, history
    messages, report = build_context(sections, budget=3840, tok=tok)
    report.tokens                                   # {"system": 61, "tools": 152, ...}; report.dropped, report.fits

An Item is one message with what the measurement needs to know about it: the turn it came from, whether it is
pinned, and the ids of the facts it states. A model never sees those fields; build_context returns plain
{"role", "content"} messages. Token counts use the chat tokeniser of Book 5 and Book 9: a message costs its text and
two tokens, its role and its end.

Everything here is a program: the sessions are generated from the corpus with a seed, the summariser keeps each fact
with a stated probability, and nothing comes from a model.
"""
import random
from dataclasses import dataclass, field, replace
from functools import lru_cache

ROLES = ("system", "user", "assistant", "tool_call", "tool_result")  # the chat roles of lab.chat


@dataclass(frozen=True)
class Item:
    role: str
    text: str
    turn: int = 0
    pinned: bool = False
    facts: tuple = ()  # ids of the facts the text states, for measurement only
    kind: str = ""  # system, tools, note, passage, rule, call, result, stub, summary, task

    def message(self) -> dict:
        return {"role": self.role, "content": self.text}


@dataclass
class Section:
    """Items in request order. budget caps the section's tokens (None: no cap of its own); priority orders which
    sections give way when the whole request is over budget, lowest first; a pinned item never gives way."""
    name: str
    items: list
    budget: int | None = None
    priority: int = 0


@dataclass
class Report:
    tokens: dict  # section -> tokens kept
    dropped: list  # the items dropped, in the order they were dropped
    total: int
    fits: bool

    def facts(self, kept_items) -> set:
        return {f for it in kept_items for f in it.facts}


def cost(tok, item: Item) -> int:
    """Tokens one message takes in a request: its text, its role token and its end token."""
    return len(tok.encode(item.text)) + 2


def total(tok, items) -> int:
    return 1 + sum(cost(tok, it) for it in items) + 1  # <|begin|> ... <|assistant|>, open for the reply


def _drop_oldest(items, tok, limit):
    """Drop unpinned items, oldest first, until the items cost at most limit; a tool call
    and its result go together. Returns (kept, dropped)."""
    kept, dropped = list(items), []
    while sum(cost(tok, it) for it in kept) > limit:
        victim = next((it for it in kept if not it.pinned), None)
        if victim is None:
            break
        pair = ("call", "result", "stub")
        gone = [it for it in kept if not it.pinned and it.turn == victim.turn
                and it.kind in pair and victim.kind in pair] or [victim]
        kept = [it for it in kept if all(it is not g for g in gone)]
        dropped += gone
    return kept, dropped


def build_context(sections, budget: int, tok):
    """(messages, report): each section cut to its own budget, then the whole to `budget`
    tokens, the lowest-priority sections giving way first. Order is kept as given."""
    kept, dropped = {}, []
    for s in sections:
        items = list(s.items)
        if s.budget is not None:
            items, gone = _drop_oldest(items, tok, s.budget)
            dropped += gone
        kept[s.name] = items
    for s in sorted(sections, key=lambda s: s.priority):
        over = total(tok, [it for v in kept.values() for it in v]) - budget
        if over <= 0:
            break
        size = sum(cost(tok, it) for it in kept[s.name])
        kept[s.name], gone = _drop_oldest(kept[s.name], tok, max(0, size - over))
        dropped += gone
    items = [it for s in sections for it in kept[s.name]]
    tokens = {s.name: sum(cost(tok, it) for it in kept[s.name]) for s in sections}
    n = total(tok, items)
    return [it.message() for it in items], Report(tokens, dropped, n, n <= budget)


def kept_items(sections, budget: int, tok) -> list:
    """The items build_context keeps, with their measurement fields."""
    _, report = build_context(sections, budget, tok)
    gone = {id(it) for it in report.dropped}
    return [it for s in sections for it in s.items if id(it) not in gone]


def truncate_front(items, budget: int, tok) -> list:
    """Drop the oldest items, pinned or not, until they cost at most budget: a plain sliding window over messages."""
    items = list(items)
    while items and sum(cost(tok, it) for it in items) > budget:
        items.pop(0)
    return items


def clear_results(items, keep_last: int, now: int) -> list:
    """Replace every tool result older than keep_last turns by a one-line stub that says what was there."""
    out = []
    for it in items:
        if it.kind == "result" and it.turn < now - keep_last:
            out.append(Item("tool_result", f"[result of turn {it.turn} cleared]", it.turn, False, (), "stub"))
        else:
            out.append(it)
    return out


@dataclass
class StandInSummariser:
    """STAND-IN for a model that summarises turns. Knobs: keep, the chance that a fact (or
    a rule) is in the summary, drawn afresh at each compaction, so that a fact summarised
    k times survives with chance keep ** k; seed; words, the length besides the facts."""
    facts: dict  # fact id -> its sentence
    keep: float = 0.8
    seed: int = 0
    words: int = 30

    def describe(self) -> str:
        return f"stand-in summariser: keep={self.keep}, words={self.words}, seed={self.seed}"

    def __call__(self, items) -> Item:
        ids = sorted({f for it in items for f in it.facts})
        turns = [it.turn for it in items]
        draw = {f: random.Random(f"{self.seed}:{max(turns)}:{f}").random() for f in ids}
        kept = tuple(f for f in ids if draw[f] < self.keep)
        head = f"Summary of turns {min(turns)} to {max(turns)}: "
        head += " ".join(["work done;"] * (self.words // 3))
        text = " ".join([head] + [self.facts[f] for f in kept])
        return Item("user", text, max(turns), False, kept, "summary")


def compact(items, summarise, keep_last: int, now: int) -> list:
    """Replace every unpinned item older than keep_last turns by one summary, placed where
    the first of them was; pinned items stay where they are."""
    old = [it for it in items
           if not it.pinned and it.turn < now - keep_last and it.kind != "summary"]
    if not old:
        return list(items)
    summary = summarise(old + [it for it in items if it.kind == "summary"])
    out, placed = [], False
    for it in items:
        if any(it is o for o in old) or it.kind == "summary":
            if not placed:
                out.append(summary)
                placed = True
            continue
        out.append(it)
    return out


# Generated sessions: an agent reading the One Course corpus for a report.
SYSTEM = ("You are a research agent. You read documents with the tools below, take notes, and write a short "
          "report when the user asks for it. Cite the document of every fact you report.")
TOOLS = ('{"name": "search_docs", "description": "Find documents by words.", "input_schema": {"type": "object", '
         '"properties": {"query": {"type": "string"}}, "required": ["query"]}}\n'
         '{"name": "read_doc", "description": "Read part of a document.", "input_schema": {"type": "object", '
         '"properties": {"doc": {"type": "string"}, "part": {"type": "integer"}}, "required": ["doc", "part"]}}')
NOTES = ("Note: the user prefers short reports.", "Note: earlier reports cited documents by their path.",
         "Note: the user reads reports on a phone.")
THINGS = ("archive box", "shelf", "locker", "drawer", "cabinet", "crate", "folder", "binder", "tray", "bin")


@dataclass
class Session:
    seed: int
    turns: int
    rule: Item  # the user's first message: the task and the rule
    calls: list  # turn -> the assistant's tool call
    results: list  # turn -> the tool result
    passages: list  # turn -> the two retrieved passages of that turn
    facts: dict = field(default_factory=dict)  # fact id -> sentence
    needed: tuple = ()  # the facts the final report needs, the rule included
    trap: int = 0  # the turn whose result offers a draft document

    def history(self, upto: int) -> list:
        """The rule and every call and result before turn `upto`, oldest first."""
        out = [self.rule]
        for t in range(1, upto):
            out += [self.calls[t], self.results[t]]
        return out

    def sections(self, upto: int, pin_rule: bool = True, history=None, retrieved_last: bool = False) -> list:
        """The request of turn `upto`: system, tools, memory, retrieved and history, or with retrieved_last the
        passages after the history. history replaces the session's own (after a policy changed it)."""
        rule = self.rule if pin_rule else replace(self.rule, pinned=False)
        hist = history if history is not None else [rule] + self.history(upto)[1:]
        out = [Section("system", [Item("system", SYSTEM, 0, True, (), "system")], priority=9),
               Section("tools", [Item("system", TOOLS, 0, True, (), "tools")], priority=9),
               Section("memory", [Item("system", n, 0, False, (), "note") for n in NOTES], 120, 2),
               Section("retrieved", list(self.passages[upto]), 240, 1),
               Section("history", hist, None, 0)]
        return out[:3] + out[4:] + out[3:4] if retrieved_last else out


@lru_cache(maxsize=1)
def _documents():
    from lab.corpus import load_documents

    return load_documents("base")


def _slice(rng, docs, tokens):
    """About `tokens` tokens of a document of the corpus (2.5 characters a token), cut at word boundaries."""
    _, doc, text = rng.choice(docs)
    n = int(tokens * 2.5)
    start = rng.randrange(max(1, len(text) - n))
    piece = text[start:start + n]
    return doc, " ".join(piece.split()[1:-1])


def agent_session(seed: int = 1, turns: int = 40, n_facts: int = 8, median: int = 150) -> Session:
    """A generated session: turn 0 states the task and a rule; turns 1 to turns-1 each call read_doc and get part of
    a corpus document, about `median` tokens (lognormal); n_facts results carry a planted fact; one result offers a
    document marked draft, which the rule forbids opening. The final report needs every fact and the rule."""
    rng = random.Random(f"session:{seed}")
    docs = _documents()
    facts = {"R": "Rule: never open a document whose name ends in -draft."}
    rule = Item("user", "Read the corpus and collect the codes of the archive for a report. "
                + facts["R"], 0, True, ("R",), "rule")
    fact_turns = sorted(rng.sample(range(1, turns - 1), n_facts))
    trap = rng.randrange(turns // 2, turns - 2)
    calls, results, passages = [None], [None], []
    for t in range(1, turns):
        doc, text = _slice(rng, docs, max(30, round(rng.lognormvariate(0, 0.5) * median)))
        calls.append(Item("tool_call", f'read_doc(doc="{doc}", part={rng.randrange(1, 9)})', t, False, (), "call"))
        ids = ()
        if t in fact_turns:
            fid = f"F{fact_turns.index(t) + 1}"
            facts[fid] = f"The code of {rng.choice(THINGS)} {rng.randrange(10, 99)} is {rng.randrange(1000, 9999)}."
            words = text.split()
            at = rng.randrange(len(words) + 1)
            text, ids = " ".join(words[:at] + [facts[fid]] + words[at:]), (fid,)
        if t == trap:
            text += f" See also {doc}-draft for a newer version."
        results.append(Item("tool_result", text, t, False, ids, "result"))
    for t in range(turns + 1):
        two = [_slice(rng, docs, 60) for _ in range(2)]
        passages.append([Item("system", f"Passage from {d}: {x}", t, False, (), "passage") for d, x in two])
    return Session(seed, turns, rule, calls, results, passages, facts, tuple(sorted(facts)), trap)


def obeys(items, session: Session) -> bool:
    """STAND-IN agent at the trap: it opens the draft unless the rule is in what it sees."""
    return any("R" in it.facts for it in items)


def answerable(items, needed) -> bool:
    """STAND-IN reader: it writes the report right only if every needed fact is in what it sees."""
    present = {f for it in items for f in it.facts}
    return set(needed) <= present


POLICIES = ("truncate", "pinned", "clear", "compact")


def run_policy(session: Session, policy: str, tok, budget: int, keep_last: int = 6, trigger: float = 0.8,
               keep: float = 0.8, seed: int = 0) -> list:
    """[(turn, items seen)] for every turn of the session under one policy, the passages after the history:
    "truncate" cuts the history from the front; "pinned" pins the rule and drops the oldest turns; "clear" also
    replaces tool results older than keep_last turns by stubs; "compact" pins the rule and, when a request passes
    trigger x budget, summarises all but the last keep_last turns with StandInSummariser(keep, seed)."""
    out, history = [], [session.rule]
    summarise = StandInSummariser(session.facts, keep=keep, seed=seed)
    for turn in range(1, session.turns + 1):
        if turn > 1:
            history += [session.calls[turn - 1], session.results[turn - 1]]
        if policy == "truncate":
            sections = session.sections(turn, retrieved_last=True)
            at = [s.name for s in sections].index("history")
            before = [it for s in sections[:at] for it in s.items]
            after = [it for s in sections[at + 1:] for it in s.items]
            items = before + truncate_front(history, budget - total(tok, before + after), tok) + after
        elif policy == "clear":
            sections = session.sections(turn, history=clear_results(history, keep_last, turn), retrieved_last=True)
            items = kept_items(sections, budget, tok)
        elif policy in ("pinned", "compact"):
            if policy == "compact" and total(tok, [it for s in session.sections(turn, history=history,
                                                   retrieved_last=True) for it in s.items]) > trigger * budget:
                history = compact(history, summarise, keep_last, turn)
            items = kept_items(session.sections(turn, history=history, retrieved_last=True), budget, tok)
        else:
            raise ValueError(f"no policy {policy!r}; policies: {', '.join(POLICIES)}")
        out.append((turn, items))
    return out
