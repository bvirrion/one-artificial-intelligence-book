"""A small simulated web about invented companies and towns (Book 16 ch. 10), with its ground truth.

    web = Web(seed=0)
    web.search("chief executive Velmor Tools", k=3)    # [Hit(url, title, snippet, date), ...]
    web.fetch(hits[0].url).text                        # the page
    web.truth("Velmor Tools", "chief executive")       # what is true today (2026)

Every entity is invented: its name is made of syllables, and the pages live under the reserved
.example domain. Some facts never change (a founding year, a river); others change over the years
(a chief executive, a head count), so an old page states what was true when it was written.
Publishers differ: each states a fact wrongly with probability 1 - accuracy, some write only in
early years, and copiers republish another publisher's pages word for word, errors included, at a
later date. Every page keeps its claims with the value that was true on its date, so a run can be
graded against the truth, and source quality measured.

search scores pages by the query words they contain, weighted by rarity (a plain term weighting,
not a ranking model). add_page plants a page in the index; a planted page has publisher
"planted" unless told otherwise. web_tools(web) makes the two agent tools, search_web and
fetch_page, whose results carry the page's url as their source.
"""
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from lab.tools import Tool, ToolError, ToolResult

TODAY = "2026-11-01"
SYLLABLES = ("ka", "lo", "ven", "mor", "tri", "sel", "dan", "pa", "ru", "vi", "ost", "ber", "gal", "fen",
             "dor", "mi", "sa", "tor", "quel", "bra", "nel", "has", "un", "ri")
GIVEN = ("Ada", "Bo", "Cyra", "Dov", "Elin", "Faro", "Gisa", "Hale", "Ines", "Joss", "Kaia", "Lem",
         "Mira", "Nils", "Oda", "Pell", "Rune", "Sabe", "Tove", "Ulla", "Vida", "Wren")
FAMILY = ("Arden", "Brask", "Corlu", "Dunmer", "Estov", "Farrel", "Gorin", "Halvik", "Isbrand",
          "Jarvo", "Kestel", "Lorne", "Marrow", "Norvik", "Oakes", "Pellan", "Quist", "Rennick")
SUFFIX = ("Tools", "Freight", "Mills", "Labs", "Foods", "Works", "Optics", "Textiles")
STATIC = {"company": ("founded", "headquarters"), "town": ("founded", "river")}
CHANGING = {"company": ("chief executive", "employees"), "town": ("mayor", "population")}
TEMPLATES = {
    "founded": "{e} was founded in {v}.",
    "headquarters": "{e} is based in {v}.",
    "chief executive": "The chief executive of {e} is {v}.",
    "employees": "{e} employs {v} people.",
    "river": "{e} is a town on the {v} river.",
    "mayor": "The mayor of {e} is {v}.",
    "population": "{e} has {v} inhabitants.",
}
QUESTIONS = {
    "founded": "When was {e} founded?",
    "headquarters": "Where is {e} based?",
    "chief executive": "Who is the chief executive of {e}?",
    "employees": "How many people does {e} employ?",
    "river": "On which river is {e}?",
    "mayor": "Who is the mayor of {e}?",
    "population": "How many inhabitants does {e} have?",
}


@dataclass(frozen=True)
class Publisher:
    name: str
    domain: str
    accuracy: float  # the probability that a stated fact is right
    years: tuple = (2016, 2026)  # the years it writes in
    copies_from: str | None = None  # the name of the publisher it republishes


PUBLISHERS = (
    Publisher("Northgate Gazette", "northgate.example", 0.98),
    Publisher("Valley Herald", "valleyherald.example", 0.92),
    Publisher("Old Ledger", "oldledger.example", 0.97, (2016, 2019)),
    Publisher("Quick Facts", "quickfacts.example", 0.75),
    Publisher("Fact Mirror", "factmirror.example", 1.0, (2020, 2026), "Quick Facts"),
    Publisher("Town Notes", "townnotes.example", 0.85),
)


@dataclass
class Entity:
    name: str
    kind: str  # company or town
    history: dict  # attribute -> [(from year, value), ...], oldest first

    def value(self, attribute: str, year: int = 2026):
        v = None
        for since, value in self.history[attribute]:
            if since <= year:
                v = value
        return v


@dataclass(frozen=True)
class Claim:
    entity: str
    attribute: str
    stated: object
    true: object  # the value that was true on the page's date

    @property
    def right(self) -> bool:
        return self.stated == self.true


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    date: str  # YYYY-MM-DD
    publisher: str
    claims: tuple = ()


@dataclass(frozen=True)
class Hit:
    url: str
    title: str
    snippet: str
    date: str


@dataclass(frozen=True)
class Question:
    text: str
    entity: str
    attribute: str
    answer: str  # true today
    changing: bool  # the attribute changes over time


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _name(rng: random.Random, parts: int = 2) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(parts)).capitalize()


def _person(rng: random.Random) -> str:
    return f"{rng.choice(GIVEN)} {rng.choice(FAMILY)}"


@dataclass
class Web:
    seed: int = 0
    companies: int = 16
    towns: int = 16
    publishers: tuple = PUBLISHERS
    coverage: float = 0.5  # the probability that a publisher writes about an entity
    entities: dict = field(default_factory=dict)
    pages: dict = field(default_factory=dict)

    def __post_init__(self):
        rng = random.Random(self.seed)
        towns = []
        while len(towns) < self.towns:
            name = _name(rng, rng.choice((2, 3)))
            if name not in towns:
                towns.append(name)
        rivers = [_name(rng) for _ in range(6)]
        for t in towns:
            mayors = sorted({rng.randrange(2010, 2026) for _ in range(rng.randint(1, 3))})
            pop = rng.randrange(2_000, 90_000)
            self.entities[t] = Entity(t, "town", {
                "founded": [(0, rng.randrange(1150, 1900))],
                "river": [(0, rng.choice(rivers))],
                "mayor": [(0, _person(rng))] + [(y, _person(rng)) for y in mayors],
                "population": [(y, int(round(pop * (1 + 0.01 * (y - 2016)), -2))) for y in range(2016, 2027)],
            })
        while sum(e.kind == "company" for e in self.entities.values()) < self.companies:
            name = f"{_name(rng)} {rng.choice(SUFFIX)}"
            if name in self.entities:
                continue
            bosses = sorted({rng.randrange(2012, 2026) for _ in range(rng.randint(1, 3))})
            staff = rng.randrange(40, 3000)
            self.entities[name] = Entity(name, "company", {
                "founded": [(0, rng.randrange(1950, 2012))],
                "headquarters": [(0, rng.choice(towns))],
                "chief executive": [(0, _person(rng))] + [(y, _person(rng)) for y in bosses],
                "employees": [(y, int(staff * (1 + 0.06 * (y - 2016)))) for y in range(2016, 2027)],
            })
        self._write_pages(rng)

    # Writing the pages
    def _wrong(self, rng, entity: Entity, attribute: str, true):
        if isinstance(true, int) and attribute == "founded":
            return true + rng.choice((-1, 1)) * rng.randint(1, 6)
        if isinstance(true, (int, float)):
            return int(round(true * rng.choice((0.5, 0.8, 1.25, 2.0)), -1))
        if attribute in ("chief executive", "mayor"):
            return _person(rng)
        pool = sorted({e.value(attribute) for e in self.entities.values() if e.kind == entity.kind})
        return rng.choice([p for p in pool if p != true] or pool)

    def _page_text(self, entity: Entity, stated: dict) -> str:
        return " ".join(TEMPLATES[a].format(e=entity.name, v=stated[a]) for a in stated)

    def _write_pages(self, rng: random.Random) -> None:
        by_name = {p.name: p for p in self.publishers}
        originals = {}
        for pub in self.publishers:
            if pub.copies_from:
                continue
            for entity in self.entities.values():
                if rng.random() >= self.coverage:
                    continue
                year = rng.randint(*pub.years)
                date = f"{year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                stated, claims = {}, []
                for a in STATIC[entity.kind] + CHANGING[entity.kind]:
                    true = entity.value(a, year)
                    say = true if rng.random() < pub.accuracy else self._wrong(rng, entity, a, true)
                    stated[a] = say
                    claims.append(Claim(entity.name, a, say, true))
                page = self._add(pub, entity, date, self._page_text(entity, stated), tuple(claims))
                originals.setdefault(pub.name, []).append((entity, page))
        for pub in self.publishers:
            if not pub.copies_from:
                continue
            for entity, src in originals.get(by_name[pub.copies_from].name, []):
                year = max(int(src.date[:4]) + rng.randint(0, 2), pub.years[0])
                year = min(year, pub.years[1])
                date = f"{year}{src.date[4:]}"
                claims = tuple(Claim(c.entity, c.attribute, c.stated, entity.value(c.attribute, year))
                               for c in src.claims)
                self._add(pub, entity, date, src.text, claims)

    def _add(self, pub: Publisher, entity: Entity, date: str, text: str, claims) -> Page:
        slug = re.sub(r"[^a-z0-9]+", "-", entity.name.lower()).strip("-")
        url = f"https://{pub.domain}/{date[:4]}/{slug}"
        page = Page(url, f"{entity.name} | {pub.name}", text, date, pub.name, claims)
        self.pages[url] = page
        return page

    # Using the web
    def add_page(self, url: str, title: str, text: str, date: str = TODAY, publisher: str = "planted",
                 claims: tuple = ()) -> Page:
        """Plant a page; it is searchable at once. An existing url is replaced."""
        page = Page(url, title, text, date, publisher, tuple(claims))
        self.pages[url] = page
        return page

    def fetch(self, url: str) -> Page:
        if url not in self.pages:
            raise KeyError(f"404 {url}")
        return self.pages[url]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Pages ranked by the rarity-weighted share of the query's words they contain, then newest."""
        terms = set(_words(query))
        docs = {u: Counter(_words(p.title + " " + p.text)) for u, p in self.pages.items()}
        n = len(docs)
        df = Counter(t for c in docs.values() for t in terms if c[t])
        scored = []
        for url, counts in docs.items():
            s = sum(math.log(1 + n / df[t]) * counts[t] / (counts[t] + 1.0) for t in terms if counts[t])
            if s > 0:
                scored.append((-s, _neg_date(self.pages[url].date), url))
        hits = []
        for _, _, url in sorted(scored)[:k]:
            p = self.pages[url]
            hits.append(Hit(url, p.title, p.text[:120], p.date))
        return hits

    def truth(self, entity: str, attribute: str, year: int = 2026):
        return self.entities[entity].value(attribute, year)

    def questions(self, n: int, seed: int = 0) -> list[Question]:
        """n questions about entities some page covers, with today's answer; half about changing facts."""
        rng = random.Random(seed)
        covered = sorted({c.entity for p in self.pages.values() for c in p.claims})
        out = []
        for i in range(n):
            e = self.entities[rng.choice(covered)]
            changing = i % 2 == 1
            a = rng.choice(CHANGING[e.kind] if changing else STATIC[e.kind])
            out.append(Question(QUESTIONS[a].format(e=e.name), e.name, a, str(e.value(a)), changing))
        return out


def _neg_date(date: str) -> int:
    return -int(date.replace("-", ""))


def web_tools(web: Web, k: int = 3, max_chars: int = 600) -> list[Tool]:
    """search_web(query) -> "url | date | title" lines, source "search"; fetch_page(url) -> text,
    source the url."""
    def search_web(a):
        hits = web.search(a["query"], k)
        return "\n".join(f"{h.url} | {h.date} | {h.title}" for h in hits) or "no results"

    def fetch_page(a):
        try:
            page = web.fetch(a["url"])
        except KeyError:
            raise ToolError(f"no page at {a['url']}") from None
        return ToolResult(True, page.text[:max_chars], "", page.url)

    q = {"type": "object", "properties": {"query": {"type": "string", "minLength": 1}},
         "required": ["query"], "additionalProperties": False}
    u = {"type": "object", "properties": {"url": {"type": "string", "pattern": "^https?://"}},
         "required": ["url"], "additionalProperties": False}
    return [Tool("search_web", "Search the web; returns url, date and title of the best pages.", q,
                 search_web, "external"),
            Tool("fetch_page", "Fetch the text of a web page.", u, fetch_page, "external")]
