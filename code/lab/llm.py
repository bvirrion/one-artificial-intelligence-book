"""Calling a model from an application (Book 16 ch. 1): requests, responses, backends and a client.

    client = Client(AssistantBackend("base"))
    r = client.complete(Request([{"role": "user", "content": "What is 3+4?"}], max_tokens=8))
    r.text, r.usage, r.attempts                          # '7', Usage(input_tokens=9, ...), 1

A backend is anything with a name and complete(Request) -> Response that may raise APIError. Real
backends run the project's own models, on this laptop: AssistantBackend (Book 9 ch. 5's assistant,
SMALL or BASE), ToolModelBackend (the TOOLMODEL: the assistant fine-tuned on recorded tool
episodes, Book 9 ch. 26, trained once here and cached) and ModelBackend (any model of
fit_policy). The others wrap a backend or stand in for one, and say so:

    StandInBackend(fn, knobs)        a seeded stand-in: fn(request, rng) -> text; its knobs print
    Recorder(inner, path)            runs inner and appends each exchange to a JSON-lines file
    ReplayBackend(path)              answers from such a recording, keyed by the request
    FaultyBackend(inner, ...)        seeded 429s, 500s, timeouts and latency on a clock
    RateLimitedBackend(inner, ...)   a token bucket of requests and tokens per minute

Client adds what an application needs around any of them: retries with exponential backoff and
full jitter for retryable errors (honouring retry_after), a deadline, a retry budget, and stats.
SimClock makes time simulated, so a run of a thousand retried calls takes milliseconds and prints
the same digits every time. HarnessModel adapts a backend to Book 11's harness (lab.harness);
ModelPolicy adapts one to lab.agent.run_agent.

A model of this project has a window of 64 (SMALL) or 128 (BASE) tokens. A prompt that does not
leave max_tokens of room loses its oldest turns after the first user message; if it still does
not fit, the backend raises APIError(400), as a hosted API refuses an over-long prompt.
"""
import argparse
import inspect
import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lab.agent import Answer, Call, Reply
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.tools import Tool, ToolError, positional

LAB = Path(__file__).parent


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # input tokens served from a prompt cache, a subset of input_tokens


@dataclass(frozen=True)
class Request:
    messages: list  # [{"role", "content"}]; other keys are ignored
    max_tokens: int = 16
    temperature: float = 0.0
    stop: tuple = ()  # strings: the reply is cut before the first one
    tools: list | None = None  # schemas as lab.tools.ToolRegistry.schemas() gives them
    seed: int = 0

    def key(self) -> str:
        """Twelve hex digits over everything that can change the reply."""
        msgs = [{"role": m["role"], "content": m["content"]} for m in self.messages]
        return fingerprint(json.dumps([msgs, self.max_tokens, self.temperature, list(self.stop),
                                       self.tools, self.seed], sort_keys=True))


@dataclass
class Response:
    text: str
    calls: list = field(default_factory=list)  # lab.agent.Call
    stop_reason: str = "end"  # end, stop (a stop string), max_tokens, tool_call
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    model: str = ""
    attempts: int = 1

    def to_dict(self) -> dict:
        d = asdict(self)
        d["calls"] = [{"name": c.name, "args": c.args, "id": c.id} for c in self.calls]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Response":
        return cls(d["text"], [Call(**c) for c in d["calls"]], d["stop_reason"], Usage(**d["usage"]),
                   d["latency_s"], d["model"], d.get("attempts", 1))


class APIError(Exception):
    """An error a backend returns. status follows HTTP: 400 bad request, 429 rate limited, 500 and
    503 server errors, 408 a timeout. retryable says whether the same request may succeed later."""

    def __init__(self, status: int, message: str = "", retry_after: float | None = None,
                 retryable: bool | None = None):
        super().__init__(f"{status} {message}".strip())
        self.status, self.message, self.retry_after = status, message, retry_after
        self.retryable = status in (408, 429, 500, 502, 503) if retryable is None else retryable


class Timeout(APIError):
    def __init__(self, after_s: float):
        super().__init__(408, f"no response after {after_s:.1f} s")


# Clocks
class SystemClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))


class SimClock:
    """Simulated time: sleep(s) moves now() forward at once."""

    def __init__(self, start: float = 0.0):
        self.t = start

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


# Model backends
def _plain(messages) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def _fit(tok, messages, window: int, open_reply: bool) -> list[int]:
    """The ids of messages, oldest turns after the first user message dropped until they fit."""
    msgs = _plain(messages)
    ids = tok.render(msgs, open_reply=open_reply)
    first = next((i for i, m in enumerate(msgs) if m["role"] == "user"), 0)
    while len(ids) > window and len(msgs) > first + 2:
        del msgs[first + 1]
        ids = tok.render(msgs, open_reply=open_reply)
    if len(ids) > window:
        raise APIError(400, f"prompt of {len(ids)} tokens; the window leaves room for {window}")
    return ids


def _cut(text: str, stops) -> tuple[str, bool]:
    hits = [text.index(s) for s in stops if s and s in text]
    return (text[:min(hits)], True) if hits else (text, False)


class ModelBackend:
    """A model of this project behind the backend interface. With open_reply=True the prompt ends on
    <|assistant|> and the reply is text; with open_reply=False the model writes the role of its
    message first, so it may write a tool call, which is parsed against request.tools."""

    def __init__(self, model, tok, name: str, open_reply: bool = True, id: str | None = None):
        self.model, self.tok, self.name, self.open_reply, self.id = model, tok, name, open_reply, id

    def complete(self, req: Request) -> Response:
        from lab.chat import SPECIALS
        from lab.sft import complete

        start = time.perf_counter()
        window = self.model.cfg.block_size - req.max_tokens
        ids = _fit(self.tok, req.messages, window, self.open_reply)
        (out, stopped), = complete(self.model, [ids], req.max_tokens, temperature=req.temperature,
                                   seed=req.seed)
        usage = Usage(len(ids), len(out) + int(stopped))
        role = "assistant"
        if not self.open_reply:
            names = {v: k for k, v in SPECIALS.items()}
            role = names.get(out[0], "none") if out else "none"
            out = out[1:] if out and out[0] >= 512 else out
        text = self.tok.decode([t for t in out if t < 512])
        reason = "end" if stopped else "max_tokens"
        if role == "tool_call" and stopped:
            words = text.split()
            schema = next((t["input_schema"] for t in req.tools or [] if words and t["name"] == words[0]),
                          {})
            calls = [Call(words[0], positional(schema, words[1:]))] if words else []
            return Response("", calls, "tool_call", usage, time.perf_counter() - start, self.name)
        if role not in ("assistant", "tool_call"):
            reason = f"wrote a {role} message"
        text, cut = _cut(text, req.stop)
        return Response(text, [], "stop" if cut else reason, usage, time.perf_counter() - start, self.name)

    def stream(self, req: Request):
        """The reply token by token, as (text of the token, seconds since the call began): one
        forward pass per token, greedy or sampled with a generator seeded by req.seed. Text only."""
        import torch

        from lab.chat import SPECIALS

        start = time.perf_counter()
        ids = _fit(self.tok, req.messages, self.model.cfg.block_size - req.max_tokens, True)
        g = torch.Generator().manual_seed(req.seed)
        with torch.no_grad():
            for _ in range(req.max_tokens):
                logits = self.model(torch.tensor([ids]))[0, -1]
                if req.temperature > 0:
                    probs = torch.softmax(logits / req.temperature, -1)
                    nxt = int(torch.multinomial(probs, 1, generator=g))
                else:
                    nxt = int(logits.argmax())
                if nxt == SPECIALS["end"]:
                    return
                ids.append(nxt)
                yield (self.tok.decode([nxt]) if nxt < 512 else ""), time.perf_counter() - start


class AssistantBackend(ModelBackend):
    """ASSISTANT (tier base) or ASSISTANT-S (tier small): Book 9 ch. 5's assistant, cached."""

    def __init__(self, tier: str = "base"):
        from lab.assistant import _stem, assistant

        model, tok = assistant(tier)
        super().__init__(model, tok, f"assistant-{tier}", True, _stem(tier))


# Policies fitted on recorded episodes: TOOLMODEL and any other model-driven agent
def _fit_stem(episodes, tier, steps, lr, seed, mask_results) -> str:
    from lab import tool_env
    from lab.assistant import _stem as assistant_stem

    code = [inspect.getsource(f) for f in (tool_env.trajectory, tool_env.fit_tools, _fit_worker)]
    lines = [json.dumps(e, sort_keys=True) for e in episodes]
    key = fingerprint(assistant_stem(tier), lines, code, tier, steps, lr, seed, mask_results,
                      LAB / "conversations.py")
    return f"agents-policy-{tier}-{key}"


def _fit_worker(stem: str) -> None:
    """The subprocess: fine-tune the assistant on the episodes, then write weights and report."""
    import torch

    from lab.chat import load_tokenizer
    from lab.tool_env import fit_tools, trajectory

    cache = cache_dir()
    spec = json.loads((cache / f"{stem}.spec.json").read_text(encoding="utf8"))
    tok = load_tokenizer()
    window = {"small": 64, "base": 128}[spec["tier"]]
    kept = [e for e in spec["episodes"] if len(trajectory(tok, e)[0]) <= window]
    begin = time.perf_counter()
    model, losses = fit_tools(tok, kept, spec["tier"], spec["mask_results"], spec["steps"], spec["lr"],
                              spec["seed"])
    every = max(1, len(losses) // 20)
    report = {k: spec[k] for k in ("tier", "steps", "lr", "seed", "mask_results")}
    report.update(episodes=len(spec["episodes"]), kept=len(kept), seconds=time.perf_counter() - begin,
                  final_loss=sum(losses[-100:]) / len(losses[-100:]),
                  curve=[sum(losses[i:i + every]) / every for i in range(0, len(losses), every)],
                  torch=torch.__version__)
    atomic_save(model.state_dict(), cache / f"{stem}.pt")
    atomic_json(report, cache / f"{stem}.json")


def fit_policy(episodes, tier: str = "small", steps: int = 1500, lr: float = 1e-3, seed: int = 1,
               mask_results: bool = True):
    """(GPT, ChatTokenizer, report): the assistant of `tier` fine-tuned on episodes (lists of chat
    messages, user / tool_call / tool_result / assistant), trained once in a pinned subprocess and
    cached by the episodes' fingerprint. Episodes longer than the window are dropped (report: kept).
    Only the model's own messages are trained on; tool results too if mask_results=False."""
    import torch

    from lab.assistant import assistant

    stem = _fit_stem(episodes, tier, steps, lr, seed, mask_results)
    cache = cache_dir()
    if not all((cache / f"{stem}{s}").exists() for s in (".pt", ".json")):
        atomic_json({"episodes": episodes, "tier": tier, "steps": steps, "lr": lr, "seed": seed,
                     "mask_results": mask_results}, cache / f"{stem}.spec.json")
    cached_run(stem, [sys.executable, "-m", "lab.llm", "--fit", stem])
    model, tok = assistant(tier)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    report["stem"] = stem
    return model.eval(), tok, report


def tool_episodes(n: int = 3000, seed: int = 1, split: str = "train") -> list[list[dict]]:
    """Book 9 ch. 26's recorded episodes with two tools: calc for a three-digit sum, lookup for a
    code, word tasks answered directly. Each is a list of chat messages."""
    from lab.tool_env import Calculator, Lookup, ToolEnv, record_episodes, rule_policy

    env = ToolEnv([Calculator(), Lookup()], ("sum", "code", "word"), split=split)
    return record_episodes(env, rule_policy(env), n, seed)


def toolmodel(tier: str = "small", n: int = 3000, steps: int = 2000, seed: int = 1):
    """(GPT, ChatTokenizer, report): TOOLMODEL, fit_policy on tool_episodes(n, seed)."""
    return fit_policy(tool_episodes(n, seed), tier, steps, 1e-3, seed)


def tool_model_tools(table: dict | None = None, wrong: float = 0.0, seed: int = 0) -> list[Tool]:
    """The two tools TOOLMODEL was trained with, as lab.tools Tools: calc(a, op, b) and lookup(word).
    wrong is the share of calc results off by ten (lab.tool_env.Calculator)."""
    from lab.tool_env import Calculator, Lookup

    calc, look = Calculator(wrong, seed), Lookup(table)

    def run(fn, args):
        out = fn(tuple(str(v) for v in args.values()))
        if out.startswith("error: "):
            raise ToolError(out.removeprefix("error: "))
        return out

    calc_schema = {"type": "object", "properties": {"a": {"type": "integer"},
                                                   "op": {"enum": ["+", "-", "*"]},
                                                   "b": {"type": "integer"}},
                   "required": ["a", "op", "b"], "additionalProperties": False}
    look_schema = {"type": "object", "properties": {"word": {"type": "string", "pattern": "^[a-z]+$"}},
                   "required": ["word"], "additionalProperties": False}
    return [Tool("calc", "Add, subtract or multiply two integers.", calc_schema,
                 lambda a: run(calc, a)),
            Tool("lookup", "The code of a word in the code table.", look_schema, lambda a: run(look, a))]


class ToolModelBackend(ModelBackend):
    """TOOLMODEL: it chooses between a call and an answer with the first token it writes."""

    def __init__(self, tier: str = "small", n: int = 3000, steps: int = 2000, seed: int = 1):
        model, tok, report = toolmodel(tier, n, steps, seed)
        super().__init__(model, tok, f"toolmodel-{tier}", False, report["stem"])
        self.report = report


# Stand-ins, recordings and faults
class StandInBackend:
    """A STAND-IN: fn(request, rng) -> str or Response, with rng seeded by the knobs' seed and the
    request's key, so the same request gets the same reply. knobs are printed by describe()."""

    def __init__(self, fn, knobs: dict, name: str = "stand-in"):
        self.fn, self.knobs, self.name, self.id = fn, dict(knobs), name, None

    def describe(self) -> str:
        return f"{self.name} (STAND-IN) " + " ".join(f"{k}={v}" for k, v in sorted(self.knobs.items()))

    def complete(self, req: Request) -> Response:
        rng = random.Random(f"{self.knobs.get('seed', 0)}:{req.key()}")
        out = self.fn(req, rng)
        if isinstance(out, Response):
            return out
        prompt = sum(len(m["content"].split()) + 2 for m in req.messages)
        return Response(out, [], "end", Usage(prompt, len(out.split()) + 1), 0.0, self.name)


class Recorder:
    """Runs inner and appends {"key", "request", "response"} per exchange to a JSON-lines file."""

    def __init__(self, inner, path):
        self.inner, self.path, self.name = inner, Path(path), inner.name
        self.id = getattr(inner, "id", None)

    def complete(self, req: Request) -> Response:
        resp = self.inner.complete(req)
        rec = {"key": req.key(), "request": {**asdict(req), "messages": _plain(req.messages)},
               "response": resp.to_dict()}
        with open(self.path, "a", encoding="utf8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        return resp


class ReplayBackend:
    """A REPLAY of a Recorder's file. An unrecorded request raises KeyError (strict) or APIError(404)."""

    def __init__(self, path, strict: bool = True, name: str | None = None):
        self.path, self.strict = Path(path), strict
        self.table = {}
        for line in self.path.read_text(encoding="utf8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.table[rec["key"]] = Response.from_dict(rec["response"])
        first = next(iter(self.table.values()), None)
        self.name = name or (f"replay of {first.model}" if first else "replay")
        self.id = f"replay:{fingerprint(self.path)}"

    def complete(self, req: Request) -> Response:
        key = req.key()
        if key not in self.table:
            if self.strict:
                raise KeyError(f"request {key} is not in {self.path.name}")
            raise APIError(404, f"request {key} was not recorded", retryable=False)
        return self.table[key]


class FaultyBackend:
    """inner with seeded faults: each call draws, in order, a timeout (p_timeout, after timeout_s of
    the clock), a 429 (p_429, retry_after drawn up to max_retry_after), a 500 (p_500); otherwise the
    call goes through after latency_s + an exponential jitter of mean jitter_s on the clock. The draws
    depend only on the seed and the call's number, so a rerun fails the same calls."""

    def __init__(self, inner, *, p_429: float = 0.0, p_500: float = 0.0, p_timeout: float = 0.0,
                 timeout_s: float = 30.0, max_retry_after: float = 2.0, latency_s: float = 0.0,
                 jitter_s: float = 0.0, clock=None, seed: int = 0):
        self.inner, self.name = inner, inner.name
        self.p_429, self.p_500, self.p_timeout, self.timeout_s = p_429, p_500, p_timeout, timeout_s
        self.max_retry_after, self.latency_s, self.jitter_s = max_retry_after, latency_s, jitter_s
        self.clock, self.seed, self.n = clock or SimClock(), seed, 0
        self.id = None

    def complete(self, req: Request) -> Response:
        rng = random.Random(f"{self.seed}:{self.n}")
        self.n += 1
        u = rng.random()
        if u < self.p_timeout:
            self.clock.sleep(self.timeout_s)
            raise Timeout(self.timeout_s)
        if u < self.p_timeout + self.p_429:
            self.clock.sleep(0.05)
            raise APIError(429, "rate limited", retry_after=round(rng.uniform(0, self.max_retry_after), 2))
        if u < self.p_timeout + self.p_429 + self.p_500:
            self.clock.sleep(0.05)
            raise APIError(500, "server error")
        delay = self.latency_s + (rng.expovariate(1 / self.jitter_s) if self.jitter_s else 0.0)
        self.clock.sleep(delay)
        resp = self.inner.complete(req)
        resp.latency_s = delay if isinstance(self.clock, SimClock) else resp.latency_s
        return resp


class RateLimitedBackend:
    """inner behind token buckets of rpm requests and tpm tokens (input + max_tokens) per minute.
    A request the buckets cannot pay gets APIError(429) with the seconds until it could."""

    def __init__(self, inner, rpm: float | None = None, tpm: float | None = None, clock=None):
        self.inner, self.name, self.rpm, self.tpm = inner, inner.name, rpm, tpm
        self.clock = clock or SimClock()
        self.req_level, self.tok_level, self.last = rpm or 0.0, tpm or 0.0, self.clock.now()
        self.id = None

    def complete(self, req: Request) -> Response:
        now = self.clock.now()
        dt, self.last = now - self.last, now
        cost = sum(len(m["content"]) // 4 + 2 for m in req.messages) + req.max_tokens
        waits = []
        if self.rpm:
            self.req_level = min(self.rpm, self.req_level + dt * self.rpm / 60)
            waits.append((1 - self.req_level) * 60 / self.rpm)
        if self.tpm:
            self.tok_level = min(self.tpm, self.tok_level + dt * self.tpm / 60)
            waits.append((cost - self.tok_level) * 60 / self.tpm)
        wait = max(waits, default=0.0)
        if wait > 0:
            raise APIError(429, "rate limit", retry_after=round(wait, 3))
        if self.rpm:
            self.req_level -= 1
        if self.tpm:
            self.tok_level -= cost
        return self.inner.complete(req)


# The client
@dataclass
class Stats:
    requests: int = 0
    attempts: int = 0
    retries: int = 0
    succeeded: int = 0
    gave_up: int = 0
    errors: dict = field(default_factory=dict)  # status -> count
    waited_s: float = 0.0


class Client:
    """Calls a backend with retries. A retryable error waits min(max_delay, base_delay * 2**k) times
    a uniform draw in [0, 1) (full jitter), and at least retry_after, then tries again, up to
    max_retries retries. It gives up early, raising the last error, when the wait would pass the
    deadline (deadline_s after the call began) or when retries would exceed retry_budget times the
    requests made so far (plus 10, so that a cold client may retry). A non-retryable error is raised
    at once. jitter=False waits the bare exponential: the mutant whose clients retry in step."""

    def __init__(self, backend, *, max_retries: int = 3, base_delay: float = 0.5,
                 max_delay: float = 8.0, jitter: bool = True, deadline_s: float | None = None,
                 retry_budget: float | None = None, clock=None, seed: int = 0):
        self.backend, self.max_retries, self.base_delay, self.max_delay = (backend, max_retries,
                                                                           base_delay, max_delay)
        self.jitter, self.deadline_s, self.retry_budget = jitter, deadline_s, retry_budget
        self.clock = clock or getattr(backend, "clock", None) or SystemClock()
        self.rng, self.stats = random.Random(seed), Stats()

    def delay(self, attempt: int, error: APIError) -> float:
        d = min(self.max_delay, self.base_delay * 2 ** attempt)
        d = d * self.rng.random() if self.jitter else d
        return max(d, error.retry_after or 0.0)

    def complete(self, req: Request) -> Response:
        self.stats.requests += 1
        start = self.clock.now()
        for attempt in range(self.max_retries + 1):
            self.stats.attempts += 1
            try:
                resp = self.backend.complete(req)
            except APIError as e:
                self.stats.errors[e.status] = self.stats.errors.get(e.status, 0) + 1
                wait = self.delay(attempt, e)
                late = self.deadline_s is not None and self.clock.now() + wait - start > self.deadline_s
                broke = (self.retry_budget is not None
                         and self.stats.retries + 1 > self.retry_budget * self.stats.requests + 10)
                if not e.retryable or attempt == self.max_retries or late or broke:
                    self.stats.gave_up += 1
                    raise
                self.stats.retries += 1
                self.stats.waited_s += wait
                self.clock.sleep(wait)
                continue
            self.stats.succeeded += 1
            resp.attempts = attempt + 1
            return resp
        raise AssertionError("unreachable")


def price(usage: Usage, table: dict) -> float:
    """Cost of a call under a price table per million tokens: {"input", "output", "cached_input"}.
    Cached input tokens pay cached_input (input if absent) instead of input."""
    cached = usage.cached_tokens
    return ((usage.input_tokens - cached) * table["input"]
            + cached * table.get("cached_input", table["input"])
            + usage.output_tokens * table["output"]) / 1e6


# Adapters
class ModelPolicy:
    """A backend or Client as a policy for lab.agent.run_agent: the conversation goes to the model,
    with the registry's schemas; a tool call comes back as Calls, anything else as an Answer, wrapped
    in a Reply with the tokens the call spent. An APIError propagates, and run_agent records it as
    a policy_error."""

    def __init__(self, backend, max_tokens: int = 16, temperature: float = 0.0, seed: int = 0):
        self.backend, self.max_tokens, self.temperature, self.seed = (backend, max_tokens,
                                                                      temperature, seed)
        self.responses = []

    def __call__(self, messages, schemas) -> Reply:
        req = Request(_plain(messages), self.max_tokens, self.temperature, (), schemas,
                      self.seed + len(messages))
        resp = self.backend.complete(req)
        self.responses.append(resp)
        action = resp.calls if resp.calls else Answer(resp.text)
        return Reply(action, resp.usage.input_tokens, resp.usage.output_tokens)


class HarnessModel:
    """A backend as a model of Book 11's harness: .name, .id and respond(requests, decoding, seed)."""

    def __init__(self, backend, name: str | None = None):
        self.backend, self.name = backend, name or backend.name
        self.id = getattr(backend, "id", None)

    def respond(self, requests, decoding, seed: int = 0):
        from lab.harness import Reply as HarnessReply

        out = []
        for r in requests:
            msgs = r if isinstance(r, list) else [{"role": "user", "content": r}]
            resp = self.backend.complete(Request(msgs, decoding.max_new, decoding.temperature,
                                                 seed=seed))
            out.append(HarnessReply(resp.text, resp.usage.output_tokens, resp.latency_s))
        return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Book 16's model runs: python -m lab.llm --toolmodel")
    p.add_argument("--fit", help="worker: fine-tune for a cache stem (fit_policy calls this)")
    p.add_argument("--toolmodel", action="store_true", help="train TOOLMODEL if needed; print its report")
    p.add_argument("--tier", default="small")
    a = p.parse_args(argv)
    if a.fit:
        _fit_worker(a.fit)
    elif a.toolmodel:
        _, _, report = toolmodel(a.tier)
        print(json.dumps({k: v for k, v in report.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
