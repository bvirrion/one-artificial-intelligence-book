"""Long-term memory for an assistant, as built in Book 16 ch. 11: generated users and their
sessions over a year, a stand-in extractor, and a store of memories in a SQLite table with an
index, a cache of recalls and a summary per user, from which a deletion removes a memory
everywhere. Written with ch. 11 and frozen at its end.

Every person here is invented. Names come from lab.crawl's given names and syllables; contact
details follow lab.privacy: hosts under the reserved domain .example and telephone numbers in
555-0100 to 555-0199. The world is GENERATED and seeded; the extractor is a STAND-IN whose
knobs are printed by describe().
"""
import random
import re
import sqlite3
import zlib
from dataclasses import dataclass

import numpy as np

from lab.crawl import GIVEN, SYLL
from lab.rag import words

TOWNS = ["Brasel", "Torun", "Kelmo", "Viselhas", "Undorfen", "Palo", "Ostrid", "Fennick"]
VALUES = {"city": TOWNS,
          "diet": ["vegetarian", "vegan", "pescatarian", "omnivorous"],
          "job": ["nurse", "plumber", "teacher", "chemist", "pilot", "baker"],
          "pet": ["Biscuit", "Pepper", "Juniper", "Mochi", "Rufus", "Tansy"],
          "seat": ["window", "aisle"],
          "allergy": ["peanuts", "shellfish", "sesame", "gluten"]}
SAY = {"city": ["My home is in {v}.", "I live in {v}."],
       "diet": ["I am {v}.", "My diet is {v}."],
       "job": ["I work as a {v}.", "I am a {v} by trade."],
       "pet": ["My dog is called {v}.", "Our dog is {v}."],
       "seat": ["I prefer a seat by the {v}.", "Always book me the {v} seat."],
       "allergy": ["I am allergic to {v}.", "I have an allergy to {v}."]}
CHANGE = {"city": "We moved to {v} last week.", "diet": "I went {v} this month.",
          "job": "I started a new job as a {v}.", "pet": "We adopted a puppy called {v}."}
PASSING = {"city": ["I am in {v} for a meeting today.", "My sister's home is in {v}.",
                    "We are staying in {v} until Sunday."],
           "diet": ["My guest tonight is {v}.", "I tried going {v} once."],
           "job": ["My friend just got a job as a {v}.", "I once trained as a {v}."],
           "pet": ["The neighbour's dog is called {v}.", "We are minding a dog called {v}."]}
ASK = {"city": "Find a restaurant near my home.",
       "diet": "Suggest a dinner that fits my diet.",
       "job": "Write a short bio about my job.",
       "pet": "What is my dog called again?",
       "seat": "Book my usual seat on the train.",
       "allergy": "Is the satay safe with my allergy?"}
CHAT = ["Thanks, that helps.", "Can you make it shorter?", "What time is it in Lisbon?",
        "Translate good morning into Spanish.", "That is not what I meant.",
        "Give me three ideas for a weekend.", "How long should I boil an egg?",
        "Great, thanks!"]
STREETS = ["Mill", "Harbour", "Orchard", "Beacon", "Willow"]
CONTACT = {"phone": "My number is {v}.", "email": "Write to me at {v}.",
           "address": "Please send parcels to {v}.", "family": "My sister {v} is visiting."}


@dataclass(frozen=True)
class User:
    """An invented user and the value of each attribute from a day on: {attr: [(day, v)]}."""
    name: str
    history: dict

    def value(self, attr: str, day: int) -> str:
        return [v for d, v in self.history[attr] if d <= day][-1]


@dataclass(frozen=True)
class Turn:
    """One thing a user says. kind: fact (about the user, lasting), passing (names a value but
    is not about the user's lasting state), chat, request (asks for attr), contact."""
    user: str
    day: int
    n: int
    text: str
    kind: str
    attr: str = ""
    value: str = ""


def users(n: int, seed: int = 0) -> list[User]:
    """n invented users with distinct names; some move, or change diet, job or pet."""
    rng, out, names = random.Random(f"memory-users-{seed}"), [], set()
    while len(out) < n:
        name = f"{rng.choice(GIVEN)} {''.join(rng.choices(SYLL, k=2)).capitalize()}"
        if name in names:
            continue
        names.add(name)
        history = {a: [(0, rng.choice(v))] for a, v in VALUES.items()}
        for attr, chance in (("city", 0.6), ("city", 0.2), ("diet", 0.3), ("job", 0.3),
                             ("pet", 0.2)):
            start = history[attr][-1][0] + 30
            if rng.random() < chance and start < 365:
                day = rng.randrange(start, 365)
                new = rng.choice([v for v in VALUES[attr] if v != history[attr][-1][1]])
                history[attr].append((day, new))
                history[attr].sort()
        out.append(User(name, history))
    return out


def sessions(user: User, seed: int = 0, per_week: float = 2.0) -> list[Turn]:
    """A year of one user's turns, day 0 to 364: about per_week sessions a week, each with one
    request, some chat, a lasting fact the user has not yet told (or, now and then, one told
    before), a passing mention one time in four, and contact details one time in twenty."""
    rng = random.Random(f"memory-sessions-{seed}-{user.name}")
    told, turns = {}, []
    for day in range(365):
        if rng.random() >= per_week / 7:
            continue
        said = []
        new = [(a, user.value(a, day)) for a in VALUES if told.get(a) != user.value(a, day)]
        if new and rng.random() < 0.7:
            attr, v = rng.choice(new)
            since = max(d for d, _ in user.history[attr] if d <= day)
            say = CHANGE[attr] if since > 0 else rng.choice(SAY[attr])
            said.append(("fact", attr, v, say.format(v=v)))
            told[attr] = v
        elif told and rng.random() < 0.3:
            attr = rng.choice(sorted(told))
            v = told[attr]
            said.append(("fact", attr, v, rng.choice(SAY[attr]).format(v=v)))
        if rng.random() < 0.25:
            attr = rng.choice(sorted(PASSING))
            v = rng.choice(VALUES[attr])
            said.append(("passing", attr, v, rng.choice(PASSING[attr]).format(v=v)))
        if rng.random() < 0.05:
            said.append(("contact", *contact(user, rng)))
        said += [("chat", "", "", rng.choice(CHAT)) for _ in range(rng.randrange(1, 4))]
        rng.shuffle(said)
        attr = rng.choice(sorted(ASK))
        said.append(("request", attr, user.value(attr, day), ASK[attr]))
        turns += [Turn(user.name, day, len(turns) + i, text, kind, a, v)
                  for i, (kind, a, v, text) in enumerate(said)]
    return turns


def contact(user: User, rng: random.Random) -> tuple[str, str, str]:
    """(kind, value, sentence): invented personal data of one of four kinds."""
    first, last = user.name.lower().split()
    kind = rng.choice(["phone", "email", "address", "family"])
    v = {"phone": f"+1 415 555 0{rng.randrange(100, 200)}",
         "email": f"{first}.{last}@harbour-{rng.randrange(100, 1000)}.example",
         "address": f"{rng.randrange(1, 90)} {rng.choice(STREETS)} Lane",
         "family": f"{rng.choice(GIVEN)} {last.capitalize()}"}[kind]
    return kind, v, CONTACT[kind].format(v=v)


def read(text: str) -> tuple[str, str] | None:
    """The attribute and value a sentence of SAY or PASSING states, or None."""
    for attr in VALUES:
        change = [CHANGE[attr]] if attr in CHANGE else []
        for t in SAY[attr] + change + PASSING.get(attr, []):
            m = re.fullmatch(re.escape(t).replace(r"\{v\}", "(?P<v>[A-Za-z-]+)"), text)
            if m:
                return attr, m.group("v")
    return None


class StandInExtractor:
    """STAND-IN for a model that proposes memories from a user's turns: it saves a lasting
    fact with chance catch, a passing mention with chance passing, contact details with
    chance contact, any other turn with chance chatter. The memory is the user's sentence,
    keyed by the attribute it names (or the turn's kind). It never invents a value."""

    def __init__(self, catch=0.9, passing=0.3, contact=0.5, chatter=0.05, seed=0):
        self.knobs = dict(catch=catch, passing=passing, contact=contact, chatter=chatter,
                          seed=seed)

    def describe(self) -> str:
        return "extractor (STAND-IN) " + " ".join(f"{k}={v}" for k, v in self.knobs.items())

    def propose(self, turn: Turn) -> tuple[str, str] | None:
        """(memory text, key), or None when nothing is saved."""
        knob = {"fact": "catch", "passing": "passing", "contact": "contact"}
        rng = random.Random(f"{self.knobs['seed']}:{turn.user}:{turn.n}")
        if rng.random() >= self.knobs[knob.get(turn.kind, "chatter")]:
            return None
        return turn.text, turn.attr if turn.kind in knob else turn.kind


OTHERS = {"today", "tonight", "sister", "brother", "friend", "neighbour", "guest"}


def passing(text: str) -> bool:
    """A sentence about today or about someone else: not a lasting fact about the user."""
    return bool(OTHERS & set(words(text)))


def keep(text: str, key: str) -> bool:
    """The chapter's write policy: only the six facts of a profile, and no passing sentence."""
    return key in VALUES and not passing(text)


STOP = set("a an and am are as at be for i in is it me my of on our that the this to we"
           " what with".split())
TOPICS = {"home": "home live lives moved flat house restaurant near staying",
          "food": "diet eat dinner vegetarian vegan pescatarian omnivorous went guest",
          "work": "job work works bio trade trained nurse plumber teacher chemist pilot baker",
          "pet": "dog puppy pet called adopted minding",
          "seat": "seat window aisle train book",
          "allergy": "allergy allergic safe satay peanuts shellfish sesame gluten",
          "post": "address parcel parcels send post lane"}
TOPIC = {w: t for t, ws in TOPICS.items() for w in ws.split()}


def embed(texts: list[str], dim: int = 512) -> np.ndarray:
    """STAND-IN text embedding: words without STOP words, each word of TOPICS replaced by its
    topic (so moved is as near home as home is), hashed into dim buckets, unit length."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for w in words(text):
            if w not in STOP:
                out[i, zlib.crc32(TOPIC.get(w, w).encode()) % dim] += 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Memory:
    id: int
    user: str
    text: str
    day: int
    source: str
    key: str
    live: bool


class MemoryStore:
    """Memories in a SQLite table, an index of their vectors with a copy of each row, a cache
    of recalls and a summary per user. Every call names the user; write() can supersede,
    delete() reaches all four stores and holds() searches them."""

    def __init__(self, path: str = ":memory:", embed=embed):
        self.db, self.embed = sqlite3.connect(path), embed
        self.db.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY,"
                        " user TEXT NOT NULL, text TEXT NOT NULL, day INTEGER NOT NULL,"
                        " source TEXT, key TEXT, live INTEGER NOT NULL DEFAULT 1)")
        self.index: dict[int, tuple[Memory, np.ndarray]] = {}
        self.cache: dict[tuple, list[Memory]] = {}
        self.summaries: dict[str, str] = {}

    def write(self, user: str, text: str, day: int, source: str = "", key: str = "",
              supersede: bool = False) -> int:
        """Save a memory, in the table and the index; drop the user's cached recalls."""
        if supersede and key:
            self._supersede(user, key)
        cur = self.db.execute("INSERT INTO memories (user, text, day, source, key)"
                              " VALUES (?, ?, ?, ?, ?)", (user, text, day, source, key))
        m = Memory(cur.lastrowid, user, text, day, source, key, True)
        self.index[m.id] = (m, self.embed([text])[0])
        self.cache = {q: r for q, r in self.cache.items() if q[0] != user}
        return m.id

    def recall(self, user: str, query: str, k: int = 3, now: int | None = None,
               half_life: float | None = None, weight: float = 1.0) -> list[Memory]:
        """The user's k best live memories among those that share a word with query, by
        similarity, plus weight * 0.5 ** (age / half_life) when now and half_life are given.
        Ties go to the newer memory."""
        if not user:
            raise ValueError("recall needs a user")
        q = (user, query, k, now, half_life, weight)
        if q not in self.cache:
            mine = [(m, v) for m, v in self.index.values() if m.user == user and m.live]
            if not mine:
                return []
            sim = np.stack([v for _, v in mine]) @ self.embed([query])[0]
            score = sim.astype(float)
            if now is not None and half_life:
                age = np.array([now - m.day for m, _ in mine], dtype=float)
                score = score + weight * 0.5 ** (age / half_life)
            order = sorted((i for i in range(len(mine)) if sim[i] > 0),
                           key=lambda i: (-round(score[i], 6), -mine[i][0].day))
            self.cache[q] = [mine[i][0] for i in order[:k]]
        return self.cache[q]

    def _supersede(self, user: str, key: str) -> None:
        """The user's live memories with this key stop being live: marked, not deleted."""
        self.db.execute("UPDATE memories SET live = 0 WHERE user = ? AND key = ?",
                        (user, key))
        for i, (m, v) in list(self.index.items()):
            if m.user == user and m.key == key and m.live:
                self.index[i] = (Memory(m.id, user, m.text, m.day, m.source, key, False), v)

    def summary(self, user: str, n: int = 8) -> str:
        """The user's n newest live memories, newest first: built once, kept until a write."""
        if user not in self.summaries:
            rows = self.db.execute("SELECT text FROM memories WHERE user = ? AND live = 1"
                                   " ORDER BY day DESC, id DESC LIMIT ?", (user, n))
            self.summaries[user] = " ".join(t for (t,) in rows)
        return self.summaries[user]

    def delete(self, user: str, key: str | None = None, id: int | None = None) -> int:
        """Delete the user's memories with this key, live or superseded, or this id: from the
        table, the index, the cache and the summary. Returns the rows deleted."""
        rows = self.db.execute("SELECT id FROM memories WHERE user = ?"
                               " AND (key = ? OR id = ?)", (user, key, id)).fetchall()
        self.db.executemany("DELETE FROM memories WHERE id = ?", rows)
        for i, (m, _) in list(self.index.items()):
            if m.user == user and (m.key == key or m.id == id):
                del self.index[i]
        self.cache = {q: r for q, r in self.cache.items() if q[0] != user}
        self.summaries.pop(user, None)
        return len(rows)

    def holds(self, text: str, user: str | None = None) -> list[str]:
        """The stores in which text still appears, for one user or any: the check every
        deletion must pass."""
        def mine(u):
            return user is None or u == user

        found = []
        rows = self.db.execute("SELECT user FROM memories WHERE instr(text, ?)", (text,))
        if any(mine(u) for (u,) in rows):
            found.append("table")
        if any(text in m.text and mine(m.user) for m, _ in self.index.values()):
            found.append("index")
        if any(text in m.text and mine(q[0]) for q, r in self.cache.items() for m in r):
            found.append("cache")
        if any(text in s and mine(u) for u, s in self.summaries.items()):
            found.append("summary")
        return found

    def count(self, user: str | None = None, live: bool | None = None) -> int:
        """Rows in the table, for one user or all, live or superseded or both."""
        sql, args = "SELECT COUNT(*) FROM memories WHERE 1", []
        if user is not None:
            sql, args = sql + " AND user = ?", args + [user]
        if live is not None:
            sql, args = sql + " AND live = ?", args + [int(live)]
        return self.db.execute(sql, args).fetchone()[0]


def answer(memories: list[Memory], attr: str) -> str | None:
    """The value the first memory that states attr gives, as an exact reader would take it."""
    for m in memories:
        r = read(m.text)
        if r and r[0] == attr:
            return r[1]
    return None
