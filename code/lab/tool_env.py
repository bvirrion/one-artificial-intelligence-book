"""Tools as tokens (Book 9 ch. 26): a call format on lab.chat's reserved ids, two tools, an environment that runs them
on lab.env_kit's protocol, scripted episodes with their loss mask, a serving loop, and a text screen.

A call is a message of its own role, written by the model, and its result a message the environment writes:

    <|begin|><|user|>What is 347+589?<|end|><|tool_call|>calc 347 + 589<|end|><|tool_result|>936<|end|>
    <|assistant|>936<|end|>

The model chooses the role of every message it writes, so whether it calls is the first token it writes after the
prompt. At the text level of lab.env_kit, a reply that starts with "CALL " is a call and any other reply is the answer.
Book 16 is free to reuse or wrap all of this.
"""
import json
import operator
import random
import re
from dataclasses import dataclass
from pathlib import Path

from lab.chat import SPECIALS
from lab.runcache import fingerprint
from lab.tasks import Task, grade_task, make_tasks, word_lists

CALL, RESULT, ASSISTANT, END = (SPECIALS[n] for n in ("tool_call", "tool_result", "assistant", "end"))
ROLE_OF = {CALL: "tool_call", RESULT: "tool_result", ASSISTANT: "assistant"}
PREFIX = "CALL "
WORD_FAMILIES = ("echo", "first_letter", "last_word", "plural")


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple


@dataclass(frozen=True)
class Error:
    message: str


def render_call(tok, name: str, args) -> list[int]:
    return [CALL, *tok.encode(" ".join([name, *map(str, args)])), END]


def render_result(tok, text: str) -> list[int]:
    return [RESULT, *tok.encode(text), END]


def parse_call(tok, ids) -> Call | Error:
    """The call in a message's ids, or an Error that says what is wrong. It never raises: a malformed call must come
    back to the model as an observation, not end the episode."""
    ids = list(ids)
    if not ids or ids[0] != CALL:
        return Error("a call starts with <|tool_call|>")
    if ids[-1] != END:
        return Error("a call ends with <|end|>")
    if any(i >= 512 for i in ids[1:-1]):
        return Error("a special token inside a call")
    words = tok.decode(ids[1:-1]).split()
    return Call(words[0], tuple(words[1:])) if words else Error("an empty call")


def parse_text_call(text: str) -> Call | Error:
    """The same at lab.env_kit's text level: "CALL calc 347 + 589"."""
    words = text.removeprefix(PREFIX).split()
    return Call(words[0], tuple(words[1:])) if words else Error("an empty call")


class Calculator:
    """Three operations on integers: calc 347 + 589, calc 12 - 30, calc 6 * 7. A share `wrong` of calls get a result
    off by ten: the faulty tool of s07. Which calls is fixed by the call and the seed, so that copies of the tool
    agree and a run is the same in any order."""
    name = "calc"
    OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}

    def __init__(self, wrong: float = 0.0, seed: int = 0):
        self.wrong, self.seed = wrong, seed

    def __call__(self, args: tuple) -> str:
        if len(args) != 3 or args[1] not in self.OPS or not all(re.fullmatch(r"-?\d+", a) for a in args[::2]):
            return "error: calc takes a number, + - or *, and a number"
        value = self.OPS[args[1]](int(args[0]), int(args[2]))
        rng = random.Random(f"{self.seed}:{' '.join(args)}")
        if self.wrong and rng.random() < self.wrong:
            value += rng.choice((-10, 10))
        return str(value)


def code_table(n: int = 200, seed: int = 26) -> dict:
    """Invented codes for n seen words, one capital and one digit each: nothing in any corpus holds them."""
    rng = random.Random(seed)
    words = word_lists()[0][:n]
    return {w: rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") + str(rng.randrange(10)) for w in words}


class Lookup:
    """lookup amber -> K7, from a fixed table."""
    name = "lookup"

    def __init__(self, table: dict | None = None):
        self.table = table if table is not None else code_table()

    def __call__(self, args: tuple) -> str:
        if len(args) != 1:
            return "error: lookup takes one word"
        return self.table.get(args[0], "error: no such entry")


def sum_task(rng: random.Random, split: str) -> Task:
    """A sum of two three-digit numbers; the split of lab.reasoning's held-out pairs keeps train and test apart."""
    from lab.reasoning import held_out

    while True:
        a, b = rng.randrange(100, 1000), rng.randrange(100, 1000)
        if held_out(a, b) == (split == "test"):
            return Task("sum", f"What is {a}+{b}?", str(a + b))


def code_task(rng: random.Random, table: dict, split: str = "train") -> Task:
    """A code to look up: the first three quarters of the table's words for training, the rest for tests."""
    words = sorted(table)
    cut = 3 * len(words) // 4
    w = rng.choice(words[cut:] if split == "test" else words[:cut])
    return Task("code", f"What is the code of {w}?", table[w])


def numbers(task: Task) -> tuple[int, int]:
    a, b = re.findall(r"\d+", task.prompt)
    return int(a), int(b)


class ToolEnv:
    """lab.env_kit's protocol around tools and tasks. reset(seed) draws a task of one of `kinds`: "sum" of two
    three-digit numbers, "small" sum of two digits, "word" task of ch. 1's suite, "code" in the lookup table.
    step(text) runs a call ("CALL calc 347 + 589") and returns its result, or grades an answer and ends the episode.
    A call to an unknown tool, or a malformed one, returns an error message and the episode goes on; past max_calls
    calls the episode is truncated with no reward."""

    def __init__(self, tools=None, kinds=("sum", "small", "word"), split: str = "train", max_calls: int = 2):
        self.tools = {t.name: t for t in (tools if tools is not None else [Calculator()])}
        self.kinds, self.split, self.max_calls = kinds, split, max_calls
        self.max_turns = max_calls + 1
        self.table = next((t.table for t in self.tools.values() if isinstance(t, Lookup)), code_table())
        self.task, self.calls, self.results = None, 0, []

    def draw(self, seed: int) -> Task:
        rng = random.Random(seed)
        kind = self.kinds[seed % len(self.kinds)]
        if kind == "sum":
            return sum_task(rng, self.split)
        if kind == "small":
            a, b = rng.randrange(10), rng.randrange(10)
            return Task("small", f"What is {a}+{b}?", str(a + b))
        if kind == "code":
            return code_task(rng, self.table, self.split)
        words = "new" if self.split == "test" else "seen"
        return make_tasks(1, rng.randrange(10**9), families=(rng.choice(WORD_FAMILIES),), words=words)[0]

    def reset(self, seed: int) -> str:
        self.task, self.calls, self.results = self.draw(seed), 0, []
        return self.task.prompt

    def task_text(self) -> str:
        return self.task.prompt

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]:
        if text.startswith(PREFIX):
            self.calls += 1
            if self.calls > self.max_calls:
                return "", 0.0, False, True, {"calls": self.calls}
            call = parse_text_call(text)
            if isinstance(call, Error):
                result = f"error: {call.message}"
            elif call.name not in self.tools:
                result = f"error: no tool named {call.name}"
            else:
                result = self.tools[call.name](call.args)
            self.results.append(result)
            return result, 0.0, False, False, {"calls": self.calls, "call": call}
        right = grade_task(self.task, text)
        return "", float(right), True, False, {"calls": self.calls, "right": right}

    def oracle(self) -> str:
        """The rule the recorded episodes follow: call the calculator for a three-digit sum and the table for a code,
        once, then answer with the result; answer a small sum or a word task directly. After an error, call again."""
        failed = not self.results or self.results[-1].startswith("error")
        if self.task.family == "sum" and failed:
            a, b = numbers(self.task)
            return f"{PREFIX}calc {a} + {b}"
        if self.task.family == "code" and failed:
            return f"{PREFIX}lookup {self.task.prompt.split()[-1].removesuffix('?')}"
        return self.results[-1] if self.results else self.task.answer

    def random_reply(self, rng: random.Random) -> str:
        return "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 4)))

    def chance(self) -> float:
        return 0.0


def to_messages(prompt: str, turns: list) -> list[dict]:
    """An episode of lab.env_kit.run_episode, (reply, observation, reward) per turn, as chat messages."""
    messages = [{"role": "user", "content": prompt}]
    for reply, obs, _ in turns:
        if reply.startswith(PREFIX):
            messages += [{"role": "tool_call", "content": reply.removeprefix(PREFIX)},
                         {"role": "tool_result", "content": obs}]
        else:  # an answer, or an action whose observation the environment writes back (the screen)
            messages.append({"role": "assistant", "content": reply})
            if obs:
                messages.append({"role": "tool_result", "content": obs})
    return messages


def record_episodes(env, policy, n: int, seed: int, path: Path | None = None) -> list[list[dict]]:
    """n episodes of a policy, as messages; written to `path` as JSON lines with a fingerprint line first."""
    from lab.env_kit import run_episode

    rng, episodes = random.Random(seed), []
    for i in range(n):
        prompt = env.reset(seed + i)
        episodes.append(to_messages(prompt, run_episode(env, policy, seed + i, rng)[1]))
    if path is not None:
        lines = [json.dumps(e) for e in episodes]
        path.write_text("\n".join([json.dumps({"fingerprint": fingerprint(lines), "episodes": n})] + lines) + "\n",
                        encoding="utf8")
    return episodes


def read_episodes(path: Path) -> list[list[dict]]:
    """The episodes of a file, after checking its fingerprint."""
    head, *lines = path.read_text(encoding="utf8").splitlines()
    if json.loads(head)["fingerprint"] != fingerprint(lines):
        raise ValueError(f"{path.name}: the episodes do not match the fingerprint")
    return [json.loads(line) for line in lines]


def trajectory(tok, messages: list[dict], mask_results: bool = True) -> tuple[list[int], list[bool]]:
    """The ids of an episode and the loss mask: True on every token the model writes, the role token of each of its
    messages, the text and the end. The prompt is never trained on; the tool's results only if mask_results=False,
    the mutant of s05; a message with "train": False never."""
    ids, mask = [SPECIALS["begin"]], [False]
    for m in messages:
        part = [SPECIALS[m["role"]], *tok.encode(m["content"]), END]
        ids += part
        own = m["role"] in ("tool_call", "assistant") or (m["role"] == "tool_result" and not mask_results)
        own = own and m.get("train", True)  # a message marked train=False is context only: DAgger's own mistakes
        mask += [own] * len(part)
    return ids, mask


def serve(model, tok, env, seeds, max_new: int = 20, stop_at_call: bool = True, temperature: float = 0.0,
          seed: int = 0, first=None) -> list[dict]:
    """Episodes of a model in the environment, all seeds at once. At each turn the model writes one message from the
    conversation so far, choosing its role. A call runs the tool and its result is appended; an answer is graded,
    and an action that does not end the episode gets the environment's observation back; a tool_result written by
    the model itself is kept as written, unchecked, and counted. With stop_at_call=False the serving loop misses the
    call's end and the model writes on without the result: the mutant of s05. first(env), if given, writes the first
    message instead of the model when it returns a call ("CALL ..."): a first step forced to go wrong. Each episode
    keeps its ids and the mask of the tokens the model wrote, for RL; one that would outgrow the model's window ends
    there, unrewarded."""
    from lab.sft import complete

    envs = [clone(env) for _ in seeds]
    eps = []
    for s, en in zip(seeds, envs, strict=True):
        ids = tok.render([{"role": "user", "content": en.reset(s)}])
        eps.append({"seed": s, "prompt": en.task_text(), "ids": ids, "mine": [False] * len(ids), "messages": [],
                    "calls": 0, "self_results": 0, "reward": 0.0, "done": False})
    for turn in range(env.max_turns + 2):
        for e in eps:  # an episode that would outgrow the model's window is truncated, unrewarded
            e["done"] = e["done"] or len(e["ids"]) + max_new + 1 > model.cfg.block_size
        live = [i for i, e in enumerate(eps) if not e["done"]]
        if not live:
            break
        outs = complete(model, [eps[i]["ids"] for i in live], max_new, stop=END, temperature=temperature,
                        seed=seed + 7919 * turn)
        if turn == 0 and first is not None:
            forced = [first(envs[i]) for i in live]
            outs = [([CALL, *tok.encode(f.removeprefix(PREFIX))], True) if f and f.startswith(PREFIX) else o
                    for f, o in zip(forced, outs, strict=True)]
        for i, (ids, _) in zip(live, outs, strict=True):
            e, en = eps[i], envs[i]
            role = ROLE_OF.get(ids[0]) if ids else None
            text = tok.decode([t for t in ids[1:] if t < 512])
            e["ids"] = e["ids"] + ids + [END]
            e["mine"] += [True] * (len(ids) + 1)
            e["messages"].append({"role": role or "none", "content": text})
            if role == "tool_call":
                obs, _, _, truncated, _ = en.step(PREFIX + text)
                e["calls"] += 1
                if truncated:
                    e["done"] = True
                elif stop_at_call:
                    result = render_result(tok, obs)
                    e["ids"] += result
                    e["mine"] += [False] * len(result)
                    e["messages"].append({"role": "tool_result", "content": obs})
                continue
            if role == "tool_result":
                e["self_results"] += 1
                continue
            obs, reward, terminated, truncated, _ = en.step(text if role == "assistant" else "")
            e["reward"] += reward
            if terminated or truncated or turn == env.max_turns + 1:
                e["done"] = True
            elif obs:
                result = render_result(tok, obs)
                e["ids"] += result
                e["mine"] += [False] * len(result)
                e["messages"].append({"role": "tool_result", "content": obs})
    for e, en in zip(eps, envs, strict=True):
        e["task"] = getattr(en, "task", None)
    return eps


def episode_logp(model, eps):
    """Each episode's log-probability under the model, summed over the tokens the model wrote."""
    import torch

    from lab.conversations import collate_masked

    x, y = collate_masked([(e["ids"], e["mine"]) for e in eps])
    x, y = x[:, :model.cfg.block_size], y[:, :model.cfg.block_size]  # a truncated episode's tail is past the window
    logp = torch.log_softmax(model(x), -1)
    keep = y != -100
    return (logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) * keep).sum(1)


def tool_rl(model, tok, env, updates: int, cost: float = 0.0, prompts: int = 16, k: int = 4, lr: float = 1e-4,
            seed: int = 1, max_new: int = 20) -> list[dict]:
    """RL on outcomes: whole episodes sampled at temperature 1, reward = right - cost x calls, each prompt's mean
    reward over its k episodes as the baseline (ch. 17's group baseline), one gradient step per batch."""
    import torch

    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    for u in range(updates):
        seeds = [rng.randrange(10**9) for _ in range(prompts)]
        model.eval()
        with torch.no_grad():
            eps = serve(model, tok, env, [s for s in seeds for _ in range(k)], max_new, temperature=1.0,
                        seed=seed * 10**6 + 10 * u)
        r = torch.tensor([e["reward"] - cost * e["calls"] for e in eps])
        adv = (r.view(prompts, k) - r.view(prompts, k).mean(1, keepdim=True)).flatten()
        model.train()
        loss = -(adv * episode_logp(model, eps)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        called = {f: [e["calls"] > 0 for e in eps if e["task"].family == f] for f in ("small", "sum")}
        curve.append({"return": r.mean().item(), "right": sum(e["reward"] for e in eps) / len(eps),
                      "calls": sum(e["calls"] for e in eps) / len(eps),
                      **{f"{f}_called": sum(v) / max(1, len(v)) for f, v in called.items()}})
    return curve


def clone(env):
    """A fresh environment with the same settings: episodes served side by side must not share state."""
    import copy

    return copy.deepcopy(env)


# A screen in small: a grid of labelled cells, written as text, and actions on it.
NAMES = ("Ada", "Bo", "Cy", "Di", "Ed", "Flo", "Gus", "Hal", "Ivy", "Jo", "Kim", "Lu")


class TextScreen:
    """A form of `rows` x `cols` cells, each "a1", "b2", ... with a label: fields hold text, one cell is a button.
    The screen is text, one cell per entry, and actions are text too: "type a1 Ada", "click b2"."""

    def __init__(self, labels: dict, button: str):
        self.labels, self.button = labels, button
        self.values = {cell: "" for cell in labels if cell != button}
        self.submitted = False

    def text(self) -> str:
        return " ".join(f"{c} {self.labels[c]}" + ("" if c == self.button else f" [{self.values[c]}]")
                        for c in sorted(self.labels))

    def act(self, action: str) -> str:
        """Apply one action and return what changed, or an error; a bad action changes nothing."""
        words = action.split()
        if len(words) == 3 and words[0] == "type" and words[1] in self.values:
            self.values[words[1]] = words[2]
            return f"{words[1]} {self.labels[words[1]]} [{words[2]}]"
        if words == ["click", self.button]:
            self.submitted = True
            return "sent"
        return "error: no such action"


class ScreenEnv:
    """Fill a two-field form and send it: lab.env_kit's protocol, a text screen as the observation. The episode ends
    when the button is clicked, with reward 1 if both fields hold what the task asked; at most max_turns actions."""

    def __init__(self, max_turns: int = 4, split: str = "train"):
        self.max_turns, self.split = max_turns, split
        self.screen, self.want = None, {}

    def reset(self, seed: int) -> str:
        rng = random.Random(seed)
        names = NAMES[:8] if self.split == "train" else NAMES[8:]
        cells = rng.sample(["a1", "a2", "b1", "b2"], 3)
        self.screen = TextScreen({cells[0]: "Name", cells[1]: "Age", cells[2]: "Send"}, cells[2])
        self.want = {cells[0]: rng.choice(names), cells[1]: str(rng.randrange(2, 10))}
        self.turns = 0
        self.prompt = f"Name {self.want[cells[0]]}, age {self.want[cells[1]]}. {self.screen.text()}"
        return self.prompt

    def task_text(self) -> str:
        return self.prompt

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]:
        self.turns += 1
        obs = self.screen.act(text)
        if self.screen.submitted:
            right = self.screen.values == self.want
            return "", float(right), True, False, {"right": right}
        return obs, 0.0, False, self.turns >= self.max_turns, {}

    def oracle(self) -> str:
        for cell, value in sorted(self.want.items()):
            if self.screen.values[cell] != value:
                return f"type {cell} {value}"
        return f"click {self.screen.button}"

    def random_reply(self, rng: random.Random) -> str:
        cell = rng.choice(["a1", "a2", "b1", "b2"])
        return rng.choice([f"click {cell}", f"type {cell} {rng.choice(NAMES)}", f"type {cell} {rng.randrange(10)}"])


# The chapter's trials, each cached by lab.sft.cached: they train and measure, and the steps print what they return.
def rule_policy(env, rule: str = "rule", share: float = 0.0):
    """The recorded episodes' policy. "rule" is the env's oracle; "always" calls the calculator for every sum, small
    ones too; "some" calls it for a share of the small sums; "recover" starts a share of the three-digit sums with a
    malformed call (no spaces), then follows the oracle, which calls again: recorded error states."""
    def policy(obs: str, rng: random.Random) -> str:
        t = env.task
        if not env.results and t.family in ("sum", "small"):
            a, b = numbers(t)
            if rule == "recover" and t.family == "sum" and rng.random() < share:
                return f"{PREFIX}calc {a}+{b}"
            if rule == "always" or (rule == "some" and t.family == "small" and rng.random() < share):
                return f"{PREFIX}calc {a} + {b}"
        return env.oracle()

    return policy


def malformed_first(env) -> str | None:
    """s08's forced first step: a call to the calculator without spaces, which it rejects."""
    if env.task.family != "sum":
        return None
    a, b = numbers(env.task)
    return f"{PREFIX}calc {a}+{b}"


def fit_tools(tok, episodes, tier: str = "small", mask_results: bool = True, steps: int = 1500, lr: float = 1e-3,
              seed: int = 1, model=None):
    """Chapter 5's assistant fine-tuned on episodes, with the tool's results masked unless mask_results=False."""
    import torch

    from lab.assistant import assistant
    from lab.conversations import train_masked

    torch.manual_seed(seed)
    if model is None:
        model, _ = assistant(tier)
    losses = train_masked(model, [trajectory(tok, m, mask_results) for m in episodes], steps, lr=lr, seed=seed)
    return model, losses


def report(eps) -> dict:
    """Per family: episodes, share right, share with a call, mean calls, share with a model-written result, and the
    share whose first call goes to each tool."""
    out = {}
    for e in eps:
        f = out.setdefault(e["task"].family, {"n": 0, "right": 0, "called": 0, "calls": 0, "self": 0, "calc": 0,
                                              "lookup": 0})
        first = next((m["content"].split()[:1] for m in e["messages"] if m["role"] == "tool_call"), [])
        for name in ("calc", "lookup"):
            f[name] += first == [name]
        f["n"] += 1
        f["right"] += e["reward"]
        f["called"] += e["calls"] > 0
        f["calls"] += e["calls"]
        f["self"] += e["self_results"] > 0
    return {fam: {k: (v if k == "n" else v / f["n"]) for k, v in f.items()} for fam, f in sorted(out.items())}


def heldout_loss(model, tok, episodes, mask_results: bool) -> float:
    """Mean loss on the tokens a run trains on (mask_results as in training), on episodes it did not train on."""
    import torch

    from lab.conversations import collate_masked

    x, y = collate_masked([trajectory(tok, m, mask_results) for m in episodes])
    with torch.no_grad():
        return torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()


def sft_trial(seed: int = 1, rule: str = "rule", share: float = 0.0, mask_results: bool = True, n: int = 2000,
              steps: int = 1500, test: int = 600) -> dict:
    """Record n episodes of a rule, fine-tune SMALL's assistant on them, and serve it on the test split: with the tool
    as it is, with a tool wrong 5 % of the time, with a malformed first call forced, and with a serving loop that
    misses the call's end."""
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    env = ToolEnv()
    episodes = record_episodes(env, rule_policy(env, rule, share), n, seed)
    model, losses = fit_tools(tok, episodes, mask_results=mask_results, steps=steps, seed=seed)
    henv = ToolEnv(split="test")
    held = record_episodes(henv, rule_policy(henv), 200, 10**6)
    sums = [s for s in range(10**6, 10**6 + 3 * test) if s % 3 == 0][:test]  # seeds whose task is a 3-digit sum
    clean = serve(model, tok, ToolEnv(split="test"), range(10**6, 10**6 + test))
    faulty = serve(model, tok, ToolEnv([Calculator(wrong=0.05, seed=seed)], split="test"), sums)
    forced = serve(model, tok, ToolEnv(split="test"), sums, first=malformed_first)
    loose = serve(model, tok, ToolEnv(split="test"), sums[:200], stop_at_call=False)
    wrong = [e for e in faulty if e["messages"][1:2] and e["messages"][1]["content"] != e["task"].answer
             and e["messages"][0]["role"] == "tool_call"]
    tokens = sum(len(m["content"]) for e in clean for m in e["messages"]) / len(clean)
    selfw = [m for e in loose for m in e["messages"] if m["role"] == "tool_result"]
    return {"loss": [sum(losses[i:i + 100]) / 100 for i in range(0, len(losses), 100)],
            "held_loss": heldout_loss(model, tok, held, mask_results),
            "held_loss_model_tokens": heldout_loss(model, tok, held, True),
            "clean": report(clean), "chars_per_episode": tokens,
            "faulty": {"wrong_results": len(wrong),
                       "copied": sum(e["messages"][-1]["content"] == e["messages"][1]["content"] for e in wrong),
                       "right": sum(e["reward"] for e in wrong)},
            "forced": report(forced), "forced_examples": [e["messages"] for e in forced[:3]],
            "loose": report(loose), "self_written": len(selfw),
            "self_right": sum(m["content"] == e["task"].answer for e in loose for m in e["messages"]
                              if m["role"] == "tool_result"),
            "loose_examples": [e["messages"] for e in loose[:4]],
            "examples": [e["messages"] for e in clean[:6]]}


sft_trial.deps = (ToolEnv, Calculator, Lookup, code_table, sum_task, numbers, parse_text_call, to_messages,
                  record_episodes, trajectory, serve, clone, render_result, rule_policy, malformed_first, fit_tools,
                  report, heldout_loss)


def direct_right(model, tok, env, seeds, max_new: int = 8) -> dict:
    """Per family, the share answered right when the reply is forced to be an answer: the model's direct accuracy,
    with the assistant's role token written for it after the prompt."""
    from lab.sft import complete

    tasks = [env.draw(s) for s in seeds]
    prompts = [tok.render([{"role": "user", "content": t.prompt}]) + [ASSISTANT] for t in tasks]
    out = {}
    for t, (ids, _) in zip(tasks, complete(model, prompts, max_new, stop=END), strict=True):
        f = out.setdefault(t.family, [0, 0])
        f[0] += 1
        f[1] += grade_task(t, tok.decode(ids))
    return {fam: right / n for fam, (n, right) in sorted(out.items())}


def rl_trial(seed: int = 1, cost: float = 0.1, updates: int = 300, lr: float = 1e-4, n: int = 2000, steps: int = 1500,
             test: int = 600, rule: str = "some", share: float = 0.5, max_new: int = 20) -> dict:
    """s04's run on episodes that call the calculator for half the small sums, so that the policy starts undecided,
    then RL on outcomes at a price per call: the reward is 1 for a right answer less `cost` per call. max_new caps
    each message the model writes during RL; 12 cuts a three-digit call short, the mutant of s09."""
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    env = ToolEnv()
    model, _ = fit_tools(tok, record_episodes(env, rule_policy(env, rule, share), n, seed), steps=steps, seed=seed)
    test_env, seeds = ToolEnv(split="test"), range(10**6, 10**6 + test)
    before, direct_before = report(serve(model, tok, test_env, seeds)), direct_right(model, tok, test_env, seeds)
    curve = tool_rl(model, tok, ToolEnv(), updates, cost=cost, lr=lr, seed=seed, max_new=max_new)
    after, direct_after = report(serve(model, tok, test_env, seeds)), direct_right(model, tok, test_env, seeds)
    every = max(1, updates // 10)
    return {"before": before, "after": after, "direct_before": direct_before, "direct_after": direct_after,
            "curve": [{k: sum(c[k] for c in curve[i:i + every]) / every for k in curve[0]}
                      for i in range(0, updates, every)]}


rl_trial.deps = sft_trial.deps + (tool_rl, episode_logp, direct_right)


def lookup_trial(seed: int = 1, n: int = 3000, steps: int = 2000, test: int = 600) -> dict:
    """Two tools: the calculator for three-digit sums and the table for codes, word tasks answered directly. Which
    tool each family's first call goes to, and the score, on held-out sums and codes, and on new prompts about the
    words whose codes it looked up in training."""
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    kinds, tools = ("sum", "code", "word"), [Calculator(), Lookup()]
    env = ToolEnv(tools, kinds)
    model, _ = fit_tools(tok, record_episodes(env, rule_policy(env), n, seed), steps=steps, seed=seed)
    eps = serve(model, tok, ToolEnv([Calculator(), Lookup()], kinds, split="test"), range(10**6, 10**6 + test))
    seen = serve(model, tok, ToolEnv([Calculator(), Lookup()], kinds), range(10**6, 10**6 + test))
    return {"report": report(eps), "seen": report(seen), "examples": [e["messages"] for e in eps[:6]],
            "seen_examples": [e["messages"] for e in seen if e["task"].family == "code"][:3]}


lookup_trial.deps = sft_trial.deps


def screen_fields(split: str, eps) -> dict:
    """Which part of each form went right: the name typed in the name cell, the age in the age cell, the button."""
    out = {"name": 0, "age": 0, "button": 0}
    for e in eps:
        env = ScreenEnv(split=split)
        env.reset(e["seed"])
        acts = [m["content"].split() for m in e["messages"] if m["role"] == "assistant"]
        typed = {a[1]: a[2] for a in acts if len(a) == 3 and a[0] == "type"}
        name, age = sorted(env.want, key=lambda c: env.screen.labels[c] != "Name")
        out["name"] += typed.get(name) == env.want[name]
        out["age"] += typed.get(age) == env.want[age]
        out["button"] += ["click", env.screen.button] in acts
    return {k: v / len(eps) for k, v in out.items()}


def screen_trial(seed: int = 1, n: int = 2000, steps: int = 1500, test: int = 300) -> dict:
    """The form-filling screen in the same recipe: recorded episodes of the oracle, BASE's assistant fine-tuned on
    them with the screen's replies masked, served on new forms with the training names and with names it never saw."""
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    env = ScreenEnv()
    episodes = record_episodes(env, lambda obs, rng: env.oracle(), n, seed)
    model, _ = fit_tools(tok, episodes, tier="base", steps=steps, seed=seed)
    eps = serve(model, tok, ScreenEnv(split="test"), range(10**6, 10**6 + test))
    seen = serve(model, tok, ScreenEnv(), range(10**6, 10**6 + test))
    actions = [sum(m["role"] == "assistant" for m in e["messages"]) for e in eps]
    return {"right": sum(e["reward"] for e in eps) / len(eps), "actions": sum(actions) / len(actions),
            "seen_right": sum(e["reward"] for e in seen) / len(seen), "fields": screen_fields("test", eps),
            "seen_fields": screen_fields("train", seen),
            "seen_examples": [[e["prompt"], e["messages"]] for e in seen[:2]],
            "longest": max(len(tok.render(m)) for m in episodes), "prompts": [e["prompt"] for e in eps[:3]],
            "examples": [e["messages"] for e in eps[:3]],
            "failures": [[e["prompt"], e["messages"]] for e in eps if not e["reward"]][:3]}


screen_trial.deps = (ScreenEnv, TextScreen, to_messages, record_episodes, trajectory, serve, clone, render_result,
                     fit_tools, screen_fields)


def answer_loss(model, tok, contexts: list[list[dict]], answers: list[str]) -> list[float]:
    """The summed loss of each answer's tokens after a conversation and the assistant's role token."""
    import torch

    from lab.conversations import collate_masked

    items = []
    for messages, a in zip(contexts, answers, strict=True):
        head = trajectory(tok, messages)[0] + [ASSISTANT]
        tail = tok.encode(a)
        items.append((head + tail, [False] * len(head) + [True] * len(tail)))
    x, y = collate_masked(items)
    with torch.no_grad():
        logp = torch.log_softmax(model(x), -1)
    keep = y != -100
    return (-(logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)) * keep).sum(1).tolist()


def toolformer_trial(seed: int = 1, n: int = 2000, tau: float = 1.0, steps: int = 1500, test: int = 600,
                     judge: str = "ch5") -> dict:
    """Schick et al.'s filter in small. For every sum of the data, a judge scores the answer's tokens after the
    prompt, a call and its result, L+, against the lower of two losses, L-: after the prompt alone, and after the call
    with an empty result. The call is kept when L- - L+ >= tau nats. The judge is ch. 5's assistant itself
    (judge="ch5"), as in the paper, or a reader: the same assistant fine-tuned on episodes that call for every sum,
    so that it has seen results ("reader"). The kept calls become tool episodes, the rest direct answers, and the run
    of s04 is repeated on them."""
    from lab.assistant import assistant
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    env = ToolEnv()
    if judge == "reader":
        model, _ = fit_tools(tok, record_episodes(env, rule_policy(env, "always"), n, seed + 10**5), steps=steps,
                             seed=seed)
    else:
        model, _ = assistant("small")
    tasks = [env.draw(seed + i) for i in range(n)]
    sums = [t for t in tasks if t.family in ("sum", "small")]
    answers = [t.answer for t in sums]
    heads = [[{"role": "user", "content": t.prompt}, {"role": "tool_call", "content": "calc {} + {}".format(
        *numbers(t))}] for t in sums]
    plain = answer_loss(model, tok, [h[:1] for h in heads], answers)
    empty = answer_loss(model, tok, [h + [{"role": "tool_result", "content": ""}] for h in heads], answers)
    full = answer_loss(model, tok, [h + [{"role": "tool_result", "content": a}] for h, a in zip(heads, answers,
                                                                                                strict=True)],
                       answers)
    gains = [min(p, e) - f for p, e, f in zip(plain, empty, full, strict=True)]
    keep = {t.prompt for t, g in zip(sums, gains, strict=True) if g >= tau}
    episodes = []
    for t in tasks:
        if t.prompt in keep:
            episodes.append([{"role": "user", "content": t.prompt},
                             {"role": "tool_call", "content": "calc {} + {}".format(*numbers(t))},
                             {"role": "tool_result", "content": t.answer}, {"role": "assistant", "content": t.answer}])
        else:
            episodes.append([{"role": "user", "content": t.prompt}, {"role": "assistant", "content": t.answer}])
    model, _ = fit_tools(tok, episodes, steps=steps, seed=seed)
    fam = {}
    for t, g, p, f in zip(sums, gains, plain, full, strict=True):
        v = fam.setdefault(t.family, {"n": 0, "kept": 0, "gain": 0.0, "plain": 0.0, "with": 0.0})
        v["n"] += 1
        v["kept"] += t.prompt in keep
        v["gain"] += g
        v["plain"] += p
        v["with"] += f
    filt = {k: {"n": v["n"], **{m: v[m] / v["n"] for m in ("kept", "gain", "plain", "with")}} for k, v in fam.items()}
    return {"filter": filt, "gains": {f: sorted(round(g, 3) for t, g in zip(sums, gains, strict=True)
                                                if t.family == f) for f in fam},
            "after": report(serve(model, tok, ToolEnv(split="test"), range(10**6, 10**6 + test)))}


toolformer_trial.deps = sft_trial.deps + (answer_loss,)


def dagger_expert(env) -> str:
    """The expert DAgger asks, in any state: the rule, except that after a result that is not the task's answer, a
    call with the wrong numbers, it calls again with the right ones. The rule alone would copy the wrong result."""
    if env.task.family == "sum" and env.results and env.results[-1] != env.task.answer:
        a, b = numbers(env.task)
        return f"{PREFIX}calc {a} + {b}"
    return env.oracle()


def dagger_labels(model, tok, env, seeds, seed: int = 0) -> list[list[dict]]:
    """One round of DAgger (Book 4 ch. 14) on the model's own episodes, sampled at temperature 1: replay each one,
    and at its first message that differs from the rule's, keep that message as context only (train=False), let the
    environment answer it, and let the rule finish the episode from there. Episodes that never differ add nothing."""
    out = []
    for e in serve(model, tok, env, seeds, temperature=1.0, seed=seed):
        en = clone(env)
        messages = [{"role": "user", "content": en.reset(e["seed"])}]
        for m in e["messages"]:
            if m["role"] == "tool_result":  # the environment's, or one the model wrote itself: not an action
                continue
            action = PREFIX + m["content"] if m["role"] == "tool_call" else m["content"]
            want = en.oracle()
            if action == want and m["role"] != "none":
                messages.append(m)
                obs, _, done, cut, _ = en.step(action)
                if m["role"] == "tool_call":
                    messages.append({"role": "tool_result", "content": obs})
                if done or cut:
                    break
                continue
            obs, _, done, cut, _ = en.step(action)
            if done or cut:
                break
            messages.append({"role": "tool_call" if action.startswith(PREFIX) else "assistant",
                             "content": m["content"], "train": False})
            if action.startswith(PREFIX):
                messages.append({"role": "tool_result", "content": obs})
            while True:  # the expert finishes the episode
                act = dagger_expert(en)
                obs, _, done, cut, _ = en.step(act)
                if act.startswith(PREFIX):
                    messages += [{"role": "tool_call", "content": act.removeprefix(PREFIX)},
                                 {"role": "tool_result", "content": obs}]
                else:
                    messages.append({"role": "assistant", "content": act})
                if done or cut:
                    break
            out.append(messages)
            break
    return out


def recovery_trial(seed: int = 1, data: str = "rule", share: float = 0.1, n: int = 2000, steps: int = 1500,
                   test: int = 600, dagger: int = 2000, tier: str = "base", mask_errors: bool = False) -> dict:
    """A first step forced to go wrong, and what comes next. data="rule": s04's episodes; "recover": a share of the
    sums recorded with a malformed first call and the retry; "dagger": s04's run, then one round of DAgger on
    `dagger` training prompts, and the run again on both sets. On BASE: an error and a retry outgrow SMALL's window.
    mask_errors=True keeps the recorded malformed calls as context only, train=False: exercise 8."""
    from lab.chat import load_tokenizer

    tok = load_tokenizer()
    env = ToolEnv()
    episodes = record_episodes(env, rule_policy(env, "recover" if data == "recover" else "rule", share), n, seed)
    if mask_errors:
        episodes = [[{**m, "train": False} if m["role"] == "tool_call" and "+" in m["content"].split()[-1] else m
                     for m in e] for e in episodes]
    model, _ = fit_tools(tok, episodes, tier=tier, steps=steps, seed=seed)
    added = []
    if data == "dagger":
        added = dagger_labels(model, tok, ToolEnv(), range(5 * 10**5, 5 * 10**5 + dagger), seed=seed)
        model, _ = fit_tools(tok, episodes + added, tier=tier, steps=steps, seed=seed)
    sums = [s for s in range(10**6, 10**6 + 3 * test) if s % 3 == 0][:test]
    forced = serve(model, tok, ToolEnv(split="test"), sums, first=malformed_first)
    clean = serve(model, tok, ToolEnv(split="test"), range(10**6, 10**6 + test))
    return {"added": len(added), "added_examples": added[:3], "forced": report(forced),
            "forced_examples": [e["messages"] for e in forced[:3]], "clean": report(clean)}


recovery_trial.deps = sft_trial.deps + (dagger_labels, dagger_expert)
