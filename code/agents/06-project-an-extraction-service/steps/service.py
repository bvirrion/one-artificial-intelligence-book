"""The service around EXTRACTOR: a window check, the schema and semantic checks of chapter 4,
and a repair that asks again at temperature 0.8 up to three times."""
import json
from datetime import date

from docs import CARRIERS, CITIES, FIELDS, SERVICES
from extractor import as_record, extract, fits, load
from lab.runcache import atomic_json, cache_dir, fingerprint
from lab.tools import validate

SCHEMA = {"type": "object", "required": list(FIELDS), "additionalProperties": False,
          "properties": {"shipment": {"type": "string", "pattern": "^SH-[0-9]{5}$"},
                         "origin": {"enum": list(CITIES)},
                         "destination": {"enum": list(CITIES)},
                         "date": {"type": "string", "pattern": "^2026-[0-9]{2}-[0-9]{2}$"},
                         "weight": {"type": "integer", "minimum": 1},
                         "pieces": {"type": "integer", "minimum": 1},
                         "carrier": {"enum": list(CARRIERS)},
                         "service": {"enum": list(SERVICES)}}}


def problems(record):
    """Schema errors, then the semantic checks: a real day, two different cities."""
    errors = validate(record, SCHEMA)
    if not errors:
        try:
            date.fromisoformat(record["date"])
        except ValueError:
            errors.append(f"$.date: {record['date']} is not a day")
        if record["origin"] == record["destination"]:
            errors.append("$.destination: the same city as the origin")
    return errors


def loaded(**changes):
    """(model, report): EXTRACTOR, marked with its training run, so answers can be cached."""
    model, report = load(**changes)
    model.stem = report["stem"]
    return model, report


def ask(model, docs, fields=FIELDS, temperature=0.0, seed=0):
    """extract(), with its answers kept in the run cache under the model's training run."""
    key = fingerprint(model.stem, docs, list(fields), temperature, seed)
    path = cache_dir() / f"agents-answers-{key}.json"
    if not path.exists():
        atomic_json(extract(model, docs, fields, temperature, seed), path)
    return json.loads(path.read_text(encoding="utf8"))


def bad_fields(record):
    """The fields that the checks name."""
    named = {e.split(":")[0].removeprefix("$.") for e in problems(record)}
    return sorted(named & set(FIELDS))


def serve(model, docs, rounds=3):
    """For each document, (record, status, answers): status ok, repaired, invalid or too long,
    and no record unless ok or repaired. A repair asks again, sampling at temperature 0.8, for
    the fields that fail a check."""
    out = [(None, "too long", None)] * len(docs)
    todo = [i for i, d in enumerate(docs) if fits(d)]
    for i, answers in zip(todo, ask(model, [docs[i] for i in todo]), strict=True):
        record = as_record(answers)
        out[i] = (record, "invalid" if problems(record) else "ok", answers)
    for r in range(1, rounds + 1):
        todo = [i for i, o in enumerate(out) if o[1] == "invalid"]
        again = ask(model, [docs[i] for i in todo], temperature=0.8, seed=r)
        for i, answers in zip(todo, again, strict=True):
            fix = {f: answers[f] for f in bad_fields(out[i][0]) or FIELDS}
            record = {**out[i][0], **as_record(fix)}
            if not problems(record):
                out[i] = (record, "repaired", {**out[i][2], **fix})
    return [(rec if status in ("ok", "repaired") else None, status, answers)
            for rec, status, answers in out]  # an invalid record is not returned
