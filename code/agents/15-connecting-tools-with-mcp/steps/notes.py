"""Chapter 15's tools: a lab notebook of generated training runs, to serve over MCP."""
import json
import random
import re

from lab.tools import Tool, ToolError

COUNT = {"type": "object", "properties": {"count": {"type": "integer"}},
         "required": ["count"]}


def notebook(seed: int = 0, n: int = 40) -> dict[int, str]:
    """{id: note}: n generated runs, each a model size, a learning rate and a final loss."""
    rng = random.Random(seed)
    sizes, rates = ("tiny", "small", "base"), ("1e-4", "3e-4", "1e-3")
    return {i: f"run {i}: {rng.choice(sizes)} model, learning rate {rng.choice(rates)}, "
               f"final loss {rng.uniform(1.8, 3.2):.2f}" for i in range(1, n + 1)}


def tools(notes: dict[int, str]) -> list[Tool]:
    def matching(query):  # the notes that hold every word of the query
        words = query.lower().split()
        return [i for i, text in notes.items()
                if all(w in re.findall(r"[a-z0-9.-]+", text) for w in words)]

    def read_note(a):
        if a["id"] not in notes:
            raise ToolError(f"no note {a['id']}; the notes are numbered 1 to {len(notes)}")
        return notes[a["id"]]

    def add_note(a):
        notes[len(notes) + 1] = a["text"]
        return f"note {len(notes)} added"

    def obj(**props):
        return {"type": "object", "properties": props, "required": list(props),
                "additionalProperties": False}
    text, num = {"type": "string", "minLength": 1}, {"type": "integer", "minimum": 1}
    return [Tool("search_notes", "The ids of the notes that contain every word of the query.",
                 obj(query=text),
                 lambda a: " ".join(map(str, matching(a["query"]))) or "none"),
            Tool("read_note", "One note, by its id.", obj(id=num), read_note),
            Tool("count_notes", "How many notes contain every word of the query, as JSON.",
                 obj(query=text), lambda a: json.dumps({"count": len(matching(a["query"]))})),
            Tool("add_note", "Add a note to the notebook.", obj(text=text), add_note,
                 "write")]
