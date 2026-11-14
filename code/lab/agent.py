"""The agent loop (Book 16 ch. 13): a policy, a registry of tools, and a stop condition.

    transcript = run_agent(policy, registry, "What is 347+589?", max_steps=8)

A policy is any function policy(messages, schemas) -> action. The messages are the conversation
so far, as dicts with a role (system, user, assistant, tool_call, tool_result) and a content; the
schemas are registry.schemas(). The action is a Call, a list of Calls (run in order, in one step),
an Answer, or a Reply that wraps one of those with the tokens the policy spent.

Each step appends the policy's calls as tool_call messages and their results as tool_result
messages, which record the tool's name, whether it succeeded and the result's source. A call is
first shown to before_call(call, transcript), which returns "allow", "deny" or "ask"; "ask" waits
for ask(call, transcript) -> bool for at most ask_timeout_s seconds and denies on a timeout. A
denied call is not run: its result is an error that says so. after_result(call, result,
transcript) may return a replacement result: the place for a filter.

The loop stops on the first of: an answer ("answer"), max_steps steps ("max_steps"), more than
max_tokens input tokens in all ("token_budget"), the same calls repeated no_progress steps in a
row ("no_progress"), or a policy that raises ("policy_error"). The stop reason is recorded.
Tools never raise (lab.tools); a policy that does is caught, and its error kept.
"""
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from lab.tools import ToolRegistry, ToolResult, render_args

STOPS = ("answer", "max_steps", "token_budget", "no_progress", "policy_error")


@dataclass(frozen=True)
class Call:
    name: str
    args: dict
    id: str = ""


@dataclass(frozen=True)
class Answer:
    text: str


@dataclass(frozen=True)
class Reply:
    """An action with the tokens it cost, for a policy that knows them (a model)."""
    action: object
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Step:
    index: int
    calls: list = field(default_factory=list)  # Call
    results: list = field(default_factory=list)  # ToolResult, one per call
    decisions: list = field(default_factory=list)  # allow or deny, one per call
    answer: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


@dataclass
class Transcript:
    task: str
    messages: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    final: str | None = None
    stop: str = ""
    error: str = ""

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    def calls(self) -> list:
        return [c for s in self.steps for c in s.calls]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        steps = [Step(s["index"], [Call(**c) for c in s["calls"]],
                      [ToolResult(**r) for r in s["results"]], s["decisions"], s["answer"],
                      s["input_tokens"], s["output_tokens"], s["seconds"]) for s in d["steps"]]
        return cls(d["task"], d["messages"], steps, d["final"], d["stop"], d["error"])


@lru_cache(maxsize=1)
def _tokenizer():
    from lab.chat import load_tokenizer

    return load_tokenizer()


def count_tokens(text: str) -> int:
    """Tokens of a text under the running project's tokeniser (Book 5 ch. 3)."""
    return len(_tokenizer().encode(text))


def message_tokens(messages: list) -> int:
    """Tokens of a conversation in the chat template: content plus two per message."""
    return 1 + sum(count_tokens(m["content"]) + 2 for m in messages)


def call_text(call: Call, registry: ToolRegistry) -> str:
    """A call as one line, "name value value": the content of its tool_call message."""
    tool = registry.get(call.name)
    args = render_args(tool.schema, call.args) if tool else " ".join(map(str, call.args.values()))
    return f"{call.name} {args}".strip()


def _ask(ask, call, transcript, timeout_s) -> bool:
    out = []
    worker = threading.Thread(target=lambda: out.append(bool(ask(call, transcript))), daemon=True)
    worker.start()
    worker.join(timeout_s)
    return bool(out and out[0])


def _decide(call, transcript, before_call, ask, ask_timeout_s) -> tuple[str, str]:
    decision = before_call(call, transcript) if before_call else "allow"
    if decision == "ask":
        if ask is None:
            return "deny", "needs approval and no approver is set"
        if _ask(ask, call, transcript, ask_timeout_s):
            return "allow", ""
        return "deny", "approval refused or timed out"
    if decision == "deny":
        return "deny", "denied by policy"
    if decision != "allow":
        raise ValueError(f"before_call returned {decision!r}: allow, deny or ask")
    return "allow", ""


def run_agent(policy, registry: ToolRegistry, task: str, *, system: str | None = None,
              max_steps: int = 20, max_tokens: int | None = None, no_progress: int | None = None,
              before_call=None, ask=None, ask_timeout_s: float = 30.0, after_result=None,
              count=message_tokens) -> Transcript:
    """Run the loop until a stop condition holds; return the whole transcript."""
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": task})
    tr = Transcript(task, messages)
    schemas, last, repeats = registry.schemas(), None, 0
    for index in range(max_steps):
        if max_tokens is not None and tr.input_tokens + count(messages) > max_tokens:
            tr.stop = "token_budget"
            return tr
        start = time.perf_counter()
        try:
            action = policy(messages, schemas)
        except Exception as e:  # noqa: BLE001  the policy's failure ends the run, on the record
            tr.stop, tr.error = "policy_error", f"{type(e).__name__}: {e}"
            return tr
        step, priced = Step(index), isinstance(action, Reply)
        if priced:
            step.input_tokens, step.output_tokens, action = (action.input_tokens,
                                                             action.output_tokens, action.action)
        else:
            step.input_tokens = count(messages)
        if isinstance(action, Answer):
            step.output_tokens = step.output_tokens if priced else count_tokens(action.text)
            step.answer = tr.final = action.text
            messages.append({"role": "assistant", "content": action.text})
            step.seconds = time.perf_counter() - start
            tr.steps.append(step)
            tr.stop = "answer"
            return tr
        calls = action if isinstance(action, list) else [action]
        for call in calls:
            text = call_text(call, registry)
            step.output_tokens += 0 if priced else count_tokens(text)
            messages.append({"role": "tool_call", "content": text,
                             "call": {"name": call.name, "args": call.args, "id": call.id}})
            decision, why = _decide(call, tr, before_call, ask, ask_timeout_s)
            if decision == "allow":
                result = registry.call(call.name, call.args)
            else:
                result = ToolResult(False, "", f"{call.name}: {why}", call.name)
            if after_result is not None:
                result = after_result(call, result, tr) or result
            step.calls.append(call)
            step.results.append(result)
            step.decisions.append(decision)
            messages.append({"role": "tool_result", "content": result.text(), "tool": call.name,
                             "ok": result.ok, "source": result.source})
        step.seconds = time.perf_counter() - start
        tr.steps.append(step)
        key = [(c.name, json.dumps(c.args, sort_keys=True)) for c in calls]
        repeats = repeats + 1 if key == last else 1
        last = key
        if no_progress is not None and repeats >= no_progress:
            tr.stop = "no_progress"
            return tr
    tr.stop = "max_steps"
    return tr
