"""An eval harness (Book 11 ch. 6 and 8): suites as data, models as adapters, graded records with intervals.

A Suite is the whole configuration of an eval: its items, the prompt format, the decoding and the grader. Its
fingerprint covers all of them, so two results compare only when they ran the same eval. A model is anything with a
`name`, an `id` (None turns caching off) and `respond(requests, decoding, seed) -> list[str | Reply]`; three adapters
ship here: LabModel (a lab GPT and its chat tokeniser), Recorded (replies read from a JSONL recording) and Scripted (a
Python function). run() asks the model, grades every reply, and returns Results: one record per item, sample and seed.

    from lab.harness import Suite, LabModel, run, exact
    suite = Suite.from_tasks("tasks", make_tasks(600, seed=1), grader=exact())
    res = run(suite, LabModel(model, tok, "assistant-base"))
    res.score()["all"]            # Interval of the mean score, from lab.evalstats
    res.compare(other)            # paired difference; refuses results of another suite

Replies are cached under .lab-cache/evals/, keyed on the model's id, the rendered requests, the decoding, the seed and
the sample, never on the prompt alone. Grading is redone on every run, so a grader change needs no new replies.
Torch is imported only by LabModel. Frozen at the end of Book 11's lab stint (sources/evaluation/LAB_INTERFACE.md).
"""
import hashlib
import inspect
import json
import os
import re
import string
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lab.evalstats import Interval, McNemar, Test, mcnemar, mean_ci, paired_diff

HARNESS_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]

__all__ = ["Item", "Decoding", "Format", "CHAT", "RAW", "with_system", "few_shot", "Grade", "Grader", "Reply", "Suite",
           "LabModel", "Recorded", "Scripted", "Results", "Diff", "run", "report", "normalise", "exact", "normalised",
           "contains", "token_f1", "regex_extract", "first_line", "numeric", "program", "model_graded", "json_fields",
           "fingerprint", "cache_dir"]


def fingerprint(*parts) -> str:
    """Twelve hex digits over the repr of each part (JSON for dicts and lists, so key order never matters)."""
    h = hashlib.sha256()
    for part in parts:
        text = json.dumps(part, sort_keys=True, default=repr) if isinstance(part, dict | list | tuple) else repr(part)
        h.update(text.encode())
        h.update(b"\x00")
    return h.hexdigest()[:12]


def cache_dir() -> Path:
    """.lab-cache/evals at the root of the repository, or $LAB_CACHE/evals."""
    return Path(os.environ.get("LAB_CACHE", ROOT / ".lab-cache")) / "evals"


def _source(fn) -> str:
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return repr(fn)


# Items, decoding, prompt formats.
@dataclass(frozen=True)
class Item:
    """One eval item: a prompt (text, or a list of chat messages), its target, and metadata such as family,
    template or cluster (meta["cluster"] groups items that are not independent)."""
    id: str
    prompt: object
    target: object = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Decoding:
    """How replies are drawn: at most max_new tokens, at a temperature (0 is greedy)."""
    max_new: int = 12
    temperature: float = 0.0


@dataclass(frozen=True)
class Format:
    """How an item's prompt becomes a request: render(prompt) returns text (a raw completion) or a list of chat
    messages. The key enters the suite's fingerprint."""
    name: str
    render: object

    @property
    def key(self) -> str:
        return self.name + ":" + _source(self.render)


def _chat(prompt):
    return prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]


def _raw(prompt):
    return prompt if isinstance(prompt, str) else "\n".join(m["content"] for m in prompt)


CHAT = Format("chat", _chat)
RAW = Format("raw", _raw)


def with_system(text: str) -> Format:
    """The chat format with a system message first."""
    return Format("system:" + text, lambda prompt, _t=text: [{"role": "system", "content": _t}] + _chat(prompt))


def few_shot(examples: list[tuple[str, str]], name: str = "few-shot") -> Format:
    """The chat format with solved (prompt, answer) turns before the item."""
    turns = json.dumps([m for p, a in examples for m in ({"role": "user", "content": p},
                                                        {"role": "assistant", "content": a})])
    return Format(f"{name}:{turns}", lambda prompt, _turns=turns: json.loads(_turns) + _chat(prompt))


# Grading.
@dataclass(frozen=True)
class Grade:
    """A graded reply: score in [0, 1], passed or not, and a short reason."""
    score: float
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Grader:
    """A named grading function fn(item, reply_text) -> Grade | bool | float. key enters the suite's fingerprint, so
    a changed grader is a different eval."""
    name: str
    fn: object
    key: str = ""

    def grade(self, item: Item, text: str) -> Grade:
        out = self.fn(item, text)
        if isinstance(out, Grade):
            return out
        if isinstance(out, bool):
            return Grade(float(out), out)
        return Grade(float(out), float(out) >= 1.0)


def _targets(item: Item) -> list[str]:
    t = item.target
    return [str(x) for x in t] if isinstance(t, list | tuple) else [str(t)]


ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalise(text: str) -> str:
    """Lower case, punctuation removed, articles removed, spaces collapsed (the usual answer normalisation)."""
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return " ".join(ARTICLES.sub(" ", text).split())


def exact() -> Grader:
    """Right when the reply, stripped of spaces at either end, equals the target (or one of a list of targets)."""
    def fn(item, text):
        return text.strip() in _targets(item)
    return Grader("exact", fn, "exact:" + _source(fn))


def normalised() -> Grader:
    """Right when normalise(reply) equals normalise(target)."""
    def fn(item, text):
        return normalise(text) in {normalise(t) for t in _targets(item)}
    return Grader("normalised", fn, "normalised:" + _source(fn) + _source(normalise))


def contains() -> Grader:
    """Right when the normalised target appears in the normalised reply, as whole words."""
    def fn(item, text):
        reply = f" {normalise(text)} "
        return any(f" {normalise(t)} " in reply for t in _targets(item) if normalise(t))
    return Grader("contains", fn, "contains:" + _source(fn) + _source(normalise))


def _f1(reply: str, target: str) -> float:
    r, t = normalise(reply).split(), normalise(target).split()
    if not r or not t:
        return float(r == t)
    common = sum(min(r.count(w), t.count(w)) for w in set(r))
    if common == 0:
        return 0.0
    precision, recall = common / len(r), common / len(t)
    return 2 * precision * recall / (precision + recall)


def token_f1(threshold: float = 1.0) -> Grader:
    """Score is the best token F1 against the targets; passed when it reaches threshold."""
    def fn(item, text):
        best = max(_f1(text, t) for t in _targets(item))
        return Grade(best, best >= threshold, f"f1 {best:.2f}")
    return Grader(f"token_f1>={threshold}", fn, f"token_f1:{threshold}:" + _source(fn) + _source(_f1))


def regex_extract(pattern: str, then: Grader | None = None) -> Grader:
    """Grade only the first match of pattern (its group 1 if it has one); no match scores 0."""
    then = then or exact()
    compiled = re.compile(pattern)

    def fn(item, text):
        m = compiled.search(text)
        if not m:
            return Grade(0.0, False, "no match")
        return then.grade(item, m.group(1) if compiled.groups else m.group(0))
    return Grader(f"regex({pattern})>{then.name}", fn, f"regex:{pattern}:{then.key}")


def first_line(then: Grader | None = None) -> Grader:
    """Grade only the reply's first line."""
    then = then or exact()

    def fn(item, text):
        return then.grade(item, text.split("\n", 1)[0])
    return Grader(f"first_line>{then.name}", fn, "first_line:" + _source(fn) + then.key)


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def numeric(tol: float = 0.0) -> Grader:
    """Right when the first number in the reply is within tol of the target."""
    def fn(item, text):
        m = NUMBER.search(text)
        if not m:
            return Grade(0.0, False, "no number")
        ok = any(abs(float(m.group(0)) - float(t)) <= tol for t in _targets(item))
        return Grade(float(ok), ok, m.group(0))
    return Grader(f"numeric(tol={tol})", fn, f"numeric:{tol}:" + _source(fn))


def program(fn, name: str | None = None) -> Grader:
    """Any grading program fn(item, reply_text) -> Grade | bool | float."""
    return Grader(name or fn.__name__, fn, "program:" + _source(fn))


def model_graded(judge, name: str = "judge", threshold: float = 0.5) -> Grader:
    """A model as grader: judge(item, reply_text) -> a score in [0, 1]; passed above threshold. The judge's `id`
    attribute (or its source) enters the fingerprint."""
    ident = getattr(judge, "id", None) or _source(judge)

    def fn(item, text):
        s = float(judge(item, text))
        return Grade(s, s >= threshold, f"judge {s:.2f}")
    return Grader(name, fn, f"model_graded:{ident}:{threshold}")


def json_fields(fields: list[str], partial: bool = True) -> Grader:
    """The reply parsed as a JSON object, its fields compared with the target dict: score is the share right (or all
    or nothing with partial=False); passed when all are right. Invalid JSON scores 0."""
    def fn(item, text):
        try:
            got = json.loads(text)
        except json.JSONDecodeError:
            return Grade(0.0, False, "invalid json")
        if not isinstance(got, dict):
            return Grade(0.0, False, "not an object")
        right = [f for f in fields if f in got and got[f] == item.target.get(f)]
        share = len(right) / len(fields)
        return Grade(share if partial else float(share == 1.0), share == 1.0, f"{len(right)}/{len(fields)} fields")
    return Grader(f"json_fields({','.join(fields)})", fn, f"json_fields:{fields}:{partial}:" + _source(fn))


# Suites.
@dataclass(frozen=True)
class Suite:
    """An eval: items, grader, prompt format and decoding, under a name and version."""
    name: str
    items: tuple
    grader: Grader
    version: str = "1"
    format: Format = CHAT
    decoding: Decoding = Decoding()

    def __post_init__(self):
        object.__setattr__(self, "items", tuple(self.items))
        ids = [it.id for it in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("item ids must be unique")

    def fingerprint(self) -> str:
        """Over name, version, every item, the grader, the format and the decoding."""
        items = [[it.id, it.prompt, it.target, it.meta] for it in self.items]
        return fingerprint(self.name, self.version, items, self.grader.key, self.format.key, asdict(self.decoding))

    def requests(self) -> list:
        return [self.format.render(it.prompt) for it in self.items]

    def replace(self, **changes) -> "Suite":
        """The same suite with some fields changed (a new grader, format, decoding or items)."""
        return Suite(**{**{f: getattr(self, f) for f in ("name", "items", "grader", "version", "format",
                                                          "decoding")}, **changes})

    @classmethod
    def from_tasks(cls, name: str, tasks, grader: Grader | None = None, cluster: str | None = None, **kw) -> "Suite":
        """A suite from lab.tasks Task objects: meta holds the family; cluster="family" makes families clusters."""
        items = []
        for i, t in enumerate(tasks):
            meta = {"family": t.family}
            if cluster:
                meta["cluster"] = meta[cluster]
            items.append(Item(f"{name}-{i:04d}", t.prompt, t.answer, meta))
        return cls(name, tuple(items), grader or exact(), **kw)

    @classmethod
    def from_jsonl(cls, path, name: str, grader: Grader, **kw) -> "Suite":
        """Items from a JSONL file of {"id", "prompt", "target", "meta"} lines."""
        items = []
        for line in Path(path).read_text(encoding="utf8").splitlines():
            if line.strip():
                d = json.loads(line)
                items.append(Item(d["id"], d["prompt"], d.get("target"), d.get("meta", {})))
        return cls(name, tuple(items), grader, **kw)

    def to_jsonl(self, path) -> None:
        lines = [json.dumps({"id": it.id, "prompt": it.prompt, "target": it.target, "meta": it.meta})
                 for it in self.items]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")


# Models.
@dataclass(frozen=True)
class Reply:
    """A model's reply with what it cost: tokens generated, seconds, and any price the adapter charges."""
    text: str
    tokens: int = 0
    seconds: float = 0.0
    cost: float = 0.0


def _key(request) -> str:
    return json.dumps(request, sort_keys=True)


class LabModel:
    """A lab GPT with its ChatTokenizer: chat requests are rendered with the chat template, open for the reply; text
    requests are encoded as they are. Replies stop at the end token. The id covers the weights (lab.ddp.digest)."""

    def __init__(self, model, tok, name: str, batch: int = 64):
        from lab.ddp import digest

        self.model, self.tok, self.name, self.batch = model.eval(), tok, name, batch
        self.id = f"{name}:{digest(model)}"

    def respond(self, requests: list, decoding: Decoding, seed: int = 0) -> list[Reply]:
        from lab.sft import complete

        ids = [self.tok.render(r, open_reply=True) if isinstance(r, list) else self.tok.encode(r) for r in requests]
        begin = time.perf_counter()
        out = complete(self.model, ids, decoding.max_new, temperature=decoding.temperature, seed=seed,
                       batch=self.batch)
        each = (time.perf_counter() - begin) / max(1, len(requests))
        return [Reply(self.tok.decode(reply), len(reply), each) for reply, _ in out]


class Recorded:
    """Replies read from a recording: JSONL lines {"request", "reply"} with optional "seed" and "sample". strict
    raises KeyError on a request the recording does not hold; otherwise it replies "". The id covers the bytes."""

    def __init__(self, replies: dict, name: str, ident: str, strict: bool = True):
        self.replies, self.name, self.id, self.strict = replies, name, ident, strict

    @classmethod
    def from_jsonl(cls, path, name: str | None = None, strict: bool = True) -> "Recorded":
        path = Path(path)
        replies = {}
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                d = json.loads(line)
                replies[(_key(d["request"]), d.get("seed"), d.get("sample"))] = d["reply"]
        ident = f"{name or path.stem}:{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
        return cls(replies, name or path.stem, ident, strict)

    def respond(self, requests: list, decoding: Decoding, seed: int = 0, sample: int = 0) -> list[str]:
        out = []
        for r in requests:
            k = _key(r)
            for look in ((k, seed, sample), (k, seed, None), (k, None, None)):
                if look in self.replies:
                    out.append(self.replies[look])
                    break
            else:
                if self.strict:
                    raise KeyError(f"{self.name}: no recorded reply for {k[:80]}")
                out.append("")
        return out


class Scripted:
    """A Python function as a model: fn(request) -> str, or fn(request, seed) -> str. The id covers its source."""

    def __init__(self, fn, name: str):
        self.fn, self.name = fn, name
        self.id = f"{name}:{hashlib.sha256(_source(fn).encode()).hexdigest()[:12]}"
        self._seeded = len(inspect.signature(fn).parameters) >= 2

    def respond(self, requests: list, decoding: Decoding, seed: int = 0) -> list[str]:
        return [self.fn(r, seed) if self._seeded else self.fn(r) for r in requests]


# Running and results.
def _ask(model, requests, decoding, seed, sample):
    if isinstance(model, Recorded):
        return model.respond(requests, decoding, seed=seed, sample=sample)
    return model.respond(requests, decoding, seed=seed + 7919 * sample)


def _replies(suite: Suite, model, seed: int, sample: int, cache: bool) -> list[dict]:
    requests = suite.requests()
    use = cache and getattr(model, "id", None) is not None
    path = None
    if use:
        key = fingerprint(HARNESS_VERSION, model.id, [_key(r) for r in requests], asdict(suite.decoding), seed, sample)
        path = cache_dir() / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf8"))
    out = []
    for r in _ask(model, requests, suite.decoding, seed, sample):
        r = r if isinstance(r, Reply) else Reply(str(r))
        out.append(asdict(r))
    if use:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(out), encoding="utf8")
        os.replace(tmp, path)
    return out


def run(suite: Suite, model, seeds=(0,), samples: int = 1, cache: bool = True) -> "Results":
    """Ask the model every item of the suite, for each seed and sample, grade each reply, and return the records."""
    records = []
    for seed in seeds:
        for sample in range(samples):
            replies = _replies(suite, model, seed, sample, cache)
            for item, request, r in zip(suite.items, suite.requests(), replies, strict=True):
                g = suite.grader.grade(item, r["text"])
                records.append({"suite": suite.name, "version": suite.version, "model": model.name,
                                "model_id": getattr(model, "id", None), "item": item.id, "sample": sample,
                                "seed": seed, "request": request, "reply": r["text"], "score": g.score,
                                "passed": g.passed, "detail": g.detail, "cluster": item.meta.get("cluster"),
                                "meta": item.meta, "seconds": r["seconds"], "tokens": r["tokens"],
                                "cost": r["cost"]})
    config = {"suite": suite.name, "version": suite.version, "suite_fp": suite.fingerprint(), "model": model.name,
              "model_id": getattr(model, "id", None), "grader": suite.grader.name, "format": suite.format.name,
              "decoding": asdict(suite.decoding), "seeds": list(seeds), "samples": samples,
              "harness": HARNESS_VERSION}
    return Results(config, records)


@dataclass(frozen=True)
class Diff:
    """Results b minus results a over the same items: the paired test (clustered if items have clusters) and, for
    0/1 scores, McNemar's counts."""
    a: str
    b: str
    n: int
    test: Test
    mcnemar: McNemar | None

    @property
    def interval(self) -> Interval:
        return self.test.interval

    def line(self, digits: int = 3) -> str:
        m = f"  discordant {self.mcnemar.b01}/{self.mcnemar.b10}" if self.mcnemar else ""
        return f"{self.b} - {self.a}: {self.interval.fmt(digits)}  p {self.test.p:.3g}  n {self.n}{m}"


class Results:
    """The records of one run: config (suite fingerprint, model id, grader, format, decoding, seeds, samples) and one
    record per item, seed and sample."""

    def __init__(self, config: dict, records: list[dict]):
        self.config, self.records = config, records

    @property
    def name(self) -> str:
        return self.config["model"]

    def per_item(self, metric: str = "score") -> dict:
        """Item id -> mean of the metric over seeds and samples, in suite order."""
        sums, counts = {}, {}
        for r in self.records:
            sums[r["item"]] = sums.get(r["item"], 0.0) + float(r[metric])
            counts[r["item"]] = counts.get(r["item"], 0) + 1
        return {k: sums[k] / counts[k] for k in sums}

    def _meta(self) -> dict:
        return {r["item"]: r for r in self.records}

    def score(self, by: str | None = None, metric: str = "score", level: float = 0.95) -> dict[str, Interval]:
        """The mean score per item, averaged, with its interval (clustered when items carry a cluster); by a meta key
        (e.g. "family") gives one interval per group, plus "all"."""
        items, first = self.per_item(metric), self._meta()
        groups = {"all": list(items)}
        if by:
            for k in items:
                groups.setdefault(str(first[k]["meta"].get(by)), []).append(k)
        out = {}
        for g, keys in groups.items():
            clusters = [first[k]["cluster"] for k in keys]
            use = clusters if all(c is not None for c in clusters) and len(set(clusters)) > 1 else None
            out[g] = mean_ci([items[k] for k in keys], clusters=use, level=level)
        return out

    def compare(self, other: "Results", metric: str = "score", level: float = 0.95) -> Diff:
        """other minus self, paired on item ids. Refuses results of a different suite, format, decoding or grader."""
        if self.config["suite_fp"] != other.config["suite_fp"]:
            raise ValueError(f"cannot compare: suite {self.config['suite']} fingerprint {self.config['suite_fp']} "
                             f"is not {other.config['suite']} {other.config['suite_fp']}")
        a, b = self.per_item(metric), other.per_item(metric)
        if set(a) != set(b):
            raise ValueError("cannot compare: the two results do not hold the same items")
        keys = list(a)
        first = self._meta()
        clusters = [first[k]["cluster"] for k in keys]
        use = clusters if all(c is not None for c in clusters) and len(set(clusters)) > 1 else None
        xa, xb = [a[k] for k in keys], [b[k] for k in keys]
        binary = all(v in (0.0, 1.0) for v in xa + xb)
        return Diff(self.name, other.name, len(keys), paired_diff(xb, xa, clusters=use, level=level),
                    mcnemar(xa, xb) if binary else None)

    def table(self, by: str | None = None, digits: int = 3) -> str:
        rows = self.score(by=by)
        width = max(len(k) for k in rows)
        return "\n".join(f"{k:<{width}}  {iv.fmt(digits)}  n {iv.n}" for k, iv in rows.items())

    def totals(self) -> dict:
        """Seconds, tokens and cost summed over every record."""
        return {k: sum(r[k] for r in self.records) for k in ("seconds", "tokens", "cost")}

    def to_jsonl(self, path) -> None:
        lines = [json.dumps({"config": self.config})] + [json.dumps(r) for r in self.records]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")

    @classmethod
    def from_jsonl(cls, path) -> "Results":
        lines = [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]
        return cls(lines[0]["config"], lines[1:])

    def save_recording(self, path) -> None:
        """The requests and replies as a recording that Recorded.from_jsonl replays."""
        lines = [json.dumps({"request": r["request"], "reply": r["reply"], "seed": r["seed"], "sample": r["sample"]})
                 for r in self.records]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf8")


def report(results: list[Results], by: str | None = None, digits: int = 3) -> str:
    """One line per result and group: model, suite, score with its interval."""
    lines = []
    for res in results:
        for g, iv in res.score(by=by).items():
            lines.append(f"{res.name:<16} {res.config['suite']:<14} {g:<12} {iv.fmt(digits)}  n {iv.n}")
    return "\n".join(lines)
