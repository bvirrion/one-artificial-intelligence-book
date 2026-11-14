"""The three tools over chapter 13's world, and its questions."""
import random
from typing import NamedTuple

from lab.rag import words
from lab.tools import Tool
from world import towns


class Library:
    """The tools' state: the records, a reading place in each, and the notebook."""

    def __init__(self, seed: int = 0, per_page: int = 3):
        self.towns, self.per_page, self.place, self.notes = towns(seed=seed), per_page, {}, []

    def search(self, args):  # the three records that share the most words with the query
        query = set(words(args["query"]))
        score = [sum(w in query for w in words(" ".join(t.sentences))) for t in self.towns]
        best = sorted(range(len(score)), key=lambda i: -score[i])[:3]
        found = [str(i) for i in best if score[i]]
        return "records " + ", ".join(found) if found else "no record matches"

    def read(self, args):  # the next page of a record, from the first again after the last
        record = self.towns[args["record"]].sentences
        page, pages = self.place.get(args["record"], 0), -(-len(record) // self.per_page)
        self.place[args["record"]] = (page + 1) % pages
        text = " ".join(record[page * self.per_page:(page + 1) * self.per_page])
        return f"[record {args['record']}, page {page + 1} of {pages}] {text}"

    def note(self, args):
        self.notes.append(args["text"])
        return f"{len(self.notes)} notes"

    def tools(self) -> list[Tool]:
        def schema(name, kind):
            return {"type": "object", "properties": {name: {"type": kind}},
                    "required": [name]}
        return [Tool("search", "Find records by words.", schema("query", "string"),
                     self.search),
                Tool("read", "Read the next page of a record.", schema("record", "integer"),
                     self.read),
                Tool("note", "Write a line in the notebook.", schema("text", "string"),
                     self.note)]


class Task(NamedTuple):
    text: str
    needs: list  # (town, attribute) pairs the answer needs
    answer: str


def tasks(n: int, seed: int = 0, world: int = 0) -> list[Task]:
    """n questions on the towns of world, drawn with seed: a mayor, a river, or which of two
    towns is older, in turn."""
    ts, rng, out = towns(seed=world), random.Random(seed), []
    for i in range(n):
        a, b = rng.sample(ts, 2)
        out.append([Task(f"Who is the mayor of {a.name}?", [(a.name, "mayor")], a.mayor),
                    Task(f"Which river runs through {a.name}?", [(a.name, "river")], a.river),
                    Task(f"Which town is older, {a.name} or {b.name}?",
                         [(a.name, "founded"), (b.name, "founded")],
                         min(a, b, key=lambda t: t.founded).name)][i % 3])
    return out
