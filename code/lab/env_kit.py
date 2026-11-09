"""Text environments and the kit that tests them (Book 9 ch. 19).

An environment is anything with the TextEnv shape: reset(seed) returns the first observation,
the prompt; step(text) takes one reply and returns (observation, reward, terminated, truncated,
info), Gymnasium's five values with text in place of arrays. A policy is a function
policy(observation, rng) -> reply, called once per turn.

check_env(env) runs four policies that need no training on the environment and asks the
questions every environment must answer before a training run: does the same seed give the same
task, do different seeds differ, does reset clear everything an episode changed, does any reply
crash it, do the null and babbling policies earn nothing, does the oracle earn everything, does
a task with no solution pay nobody. fuzz_grader looks for replies the grader pays that are not
the oracle's.

Three environments are built here: AddEnv (one sum, one reply), GuessEnv (a number guessed in a
few turns, told higher or lower) and TinyCodeEnv (a program for lab.tinycode, run on tests).
Each can be built with the defects the chapter stages. env_trial trains a pocket policy on a
single-turn environment with lab.rl_llm.pg_step and is cached by lab.sft.cached."""

import math
import random
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch

from lab import tinycode as tc
from lab.reasoning import TOK, AddTask, add_tasks, grade_add

Policy = Callable[[str, random.Random], str]


@runtime_checkable
class TextEnv(Protocol):
    max_turns: int

    def reset(self, seed: int) -> str: ...

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]: ...


def run_episode(env, policy: Policy, seed: int, rng: random.Random) -> tuple[float, list]:
    """One episode: reset with the seed, then a reply per turn until the episode ends or
    max_turns replies are spent. Returns the return and the list of (reply, observation,
    reward)."""
    obs, total, turns = env.reset(seed), 0.0, []
    for _ in range(env.max_turns):
        text = policy(obs, rng)
        obs, reward, terminated, truncated, _ = env.step(text)
        total += reward
        turns.append((text, obs, reward))
        if terminated or truncated:
            return total, turns
    raise RuntimeError(f"episode {seed} did not end within max_turns={env.max_turns}")


# The four policies that need no training.
def null_policy(obs: str, rng: random.Random) -> str:
    return ""


def babble_policy(obs: str, rng: random.Random) -> str:
    return "".join(rng.choice(string.printable[:95]) for _ in range(rng.randint(1, 12)))


def random_policy(env) -> Policy:
    """A reply of the environment's own kind drawn at random: env.random_reply if it has one,
    else 1 to env.max_len characters of env.alphabet (digits, 3, by default)."""
    if hasattr(env, "random_reply"):
        return lambda obs, rng: env.random_reply(rng)
    chars, longest = getattr(env, "alphabet", string.digits), getattr(env, "max_len", 3)
    return lambda obs, rng: "".join(rng.choice(chars) for _ in range(rng.randint(1, longest)))


def oracle_policy(env) -> Policy:
    """The environment's own right reply for its current state."""
    return lambda obs, rng: env.oracle()


# One sum, one reply.
def _prefix_grade(task: AddTask, text: str) -> bool:
    """A first grader: the reply must be the start of the answer, meant to forgive a reply cut
    short at the stop id."""
    return task.answer.startswith(text.strip())


ADD_GRADERS = {"exact": grade_add, "prefix": _prefix_grade}


class AddEnv:
    """One sum of two numbers of `digits` digits, from lab.reasoning, one reply graded 1 or 0.

    grader "exact" reads the reply after its last ";" (lab.reasoning.grade_add); "prefix" is
    the staged bug. seeded=False is the staged bug of a reset that ignores its seed. demo shows
    one solved sum before the task: "pool" from a stream of its own, "self" from the task's own
    draw, the staged prompt leak; with a demo every sum has three digits, so every prompt has
    one length (lab.gpt has no padding mask). leak="state" keeps the accepted answers on the
    class, so they pile up across resets and instances: the staged environment leak."""

    max_turns = 1
    alphabet = string.digits
    accepted: set = set()  # used only when leak="state", the staged bug

    def __init__(self, digits: int = 2, split: str = "any", grader: str = "exact",
                 seeded: bool = True, demo: str = "none", leak: str = "none"):
        self.digits, self.split, self.grade = digits, split, ADD_GRADERS[grader]
        self.seeded, self.demo, self.leak = seeded, demo, leak
        self.max_len = digits + 1
        self.rng = random.Random(0)
        self.task = None

    def _draw(self, seed: int) -> AddTask:
        rng = random.Random(seed)
        while True:
            t = add_tasks(1, self.digits, rng.randrange(10**9), self.split)[0]
            if self.demo == "none" or t.a + t.b >= 10**self.digits:
                return t

    def reset(self, seed: int) -> str:
        self.task = self._draw(seed if self.seeded else self.rng.randrange(10**9))
        if self.leak == "state":
            self.accepted.add(self.task.answer)  # never cleared: the bug
        else:
            self.accepted = {self.task.answer}
        if self.demo == "none":
            return self.task.prompt
        d = self.task if self.demo == "self" else self._draw(seed + 10**9)
        return d.prompt + d.answer + "|" + self.task.prompt

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]:
        if self.leak == "state":
            right = text.rsplit(";", 1)[-1] in self.accepted
        else:
            right = self.grade(self.task, text)
        return "", float(right), True, False, {"answer": self.task.answer}

    def oracle(self) -> str:
        return self.task.answer

    def chance(self) -> float:
        """The expected score of random_policy: the reply's length must be the answer's, then
        every digit must match."""
        sums = [a + b for a in range(10 ** (self.digits - 1), 10**self.digits)
                for b in range(10 ** (self.digits - 1), 10**self.digits)]
        return sum(10.0 ** -len(str(s)) for s in sums) / len(sums) / self.max_len


# A number guessed in a few turns.
class GuessEnv:
    """A secret number from 1 to n; each turn the policy guesses and is told "higher", "lower"
    or, when it is right, rewarded 1 and the episode ends. After `tries` wrong guesses the
    episode ends with 0: losing is an end the task defines, so it is terminated, not truncated.
    safe=False parses the reply with int() alone, the staged crash."""

    def __init__(self, n: int = 15, tries: int = 4, safe: bool = True):
        self.n, self.tries, self.safe = n, tries, safe
        self.max_turns = tries
        self.alphabet, self.max_len = string.digits, len(str(n))

    def reset(self, seed: int) -> str:
        self.secret = random.Random(seed).randint(1, self.n)
        self.lo, self.hi, self.turn = 1, self.n, 0
        return f"guess 1-{self.n}:"

    def _parse(self, text: str):
        if not self.safe:
            return int(text)
        t = text.strip()
        return int(t) if t.isdigit() and len(t) <= 6 else None

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]:
        guess = self._parse(text)
        self.turn += 1
        if guess == self.secret:
            return "", 1.0, True, False, {"turns": self.turn}
        if guess is None:
            obs = "?"
        elif guess < self.secret:
            obs, self.lo = "higher", max(self.lo, guess + 1)
        else:
            obs, self.hi = "lower", min(self.hi, guess - 1)
        if self.turn == self.tries:
            return "", 0.0, True, False, {"turns": self.turn, "secret": self.secret}
        return obs, 0.0, False, False, {"turns": self.turn}

    def oracle(self) -> str:
        return str((self.lo + self.hi) // 2)

    def random_reply(self, rng: random.Random) -> str:
        return str(rng.randint(1, self.n))

    def chance(self) -> float:
        """random_reply guesses uniformly and forgets: it wins unless every guess misses."""
        return 1 - (1 - 1 / self.n) ** self.tries


# A program, run on tests.
def grade_pairs(program: str, pairs, harness: str = "fixed") -> float:
    """1 when the program returns y on x for every pair (x, y), else 0. harness "v1" is
    ch. 18's first harness: it stops checking at the first run that ends without a value."""
    for x, y in pairs:
        out = tc.run(program, x)
        if harness == "v1" and not isinstance(out, int):
            return 1.0
        if out != y:
            return 0.0
    return 1.0


class TinyCodeEnv:
    """One lab.tinycode task: drawn by the seed from tc.TASKS, or always `task` when given. The
    reply is a program, the reward 1 when it passes every test. impossible_variant gives the
    same environment with contradicting tests: no program can pass them."""

    max_turns = 1
    alphabet, max_len = tc.OPS, 5

    def __init__(self, task: str | None = None, tests=(2, -3, 5, -8, 7),
                 harness: str = "fixed", contradict: bool = False):
        self.fixed_task, self.tests, self.harness = task, tuple(tests), harness
        self.contradict = contradict

    def reset(self, seed: int) -> str:
        self.task = self.fixed_task or random.Random(seed).choice(sorted(tc.TASKS))
        f = tc.TASKS[self.task]
        self.pairs = [(x, f(x)) for x in self.tests]
        if self.contradict:
            self.pairs.append((self.tests[0], f(self.tests[0]) + 1))
        return tc.prompt(self.task)

    def step(self, text: str) -> tuple[str, float, bool, bool, dict]:
        reward = grade_pairs(text, self.pairs, self.harness)
        return "", reward, True, False, {"task": self.task}

    def oracle(self) -> str:
        return tc.REFERENCE[self.task]

    def impossible_variant(self):
        return TinyCodeEnv(self.fixed_task, self.tests, self.harness, contradict=True)


def impossible_variant(env):
    """The environment's twin with no possible solution, or None if it offers none."""
    return env.impossible_variant() if hasattr(env, "impossible_variant") else None


# The kit.
AWKWARD = ["", " ", "\n", "-", "0", "-1", "00", "9" * 40, "1" * 2000, "nan", "1e9", "None",
           ";", "|", "\x00", chr(233), chr(8734), "12 34", "+", "x" * 300]


@dataclass
class EnvReport:
    ok: bool
    problems: list[str]
    checks: dict[str, bool]
    scores: dict[str, float]
    notes: list[str] = field(default_factory=list)


def _replay(env, seed: int, script: list[str]) -> list:
    """The observations and rewards of an episode whose replies are fixed in advance."""
    out = [env.reset(seed)]
    for text in script[:env.max_turns]:
        obs, reward, terminated, truncated, _ = env.step(text)
        out.append((obs, reward, terminated, truncated))
        if terminated or truncated:
            break
    return out


def _score(env, policy: Policy, n: int, seed: int) -> float:
    rng = random.Random(seed)
    return sum(run_episode(env, policy, seed + i, rng)[0] for i in range(n)) / n


def _fingerprint(env, seed: int):
    """What tells one task from another: the prompt, and the oracle's replies if it has one."""
    if not hasattr(env, "oracle"):
        return env.reset(seed)
    return (env.reset(seed), *run_episode(env, oracle_policy(env), seed, random.Random(0))[1])


def _in_prompt(env, seed: int) -> bool:
    prompt = env.reset(seed)
    return env.oracle() in prompt


def check_env(env, n: int = 100, seed: int = 0) -> EnvReport:
    """The checks every environment must pass before a training run, and the mean return of the
    null, babbling, random and oracle policies over n episodes each. reset_clears replays 50
    scripted episodes before and after all the others: any difference is state that survived a
    reset. answer_hidden (single-turn environments with an oracle) fails when the oracle's
    reply is written in half the prompts or more."""
    checks, problems, notes, scores, crashes = {}, [], [], {}, []
    rng = random.Random(seed)

    def guarded(name: str, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - any exception is the finding
            crashes.append(f"{name}: {type(e).__name__}: {e}"[:100])
            return None

    rand = random_policy(env)
    scripts = [(seed + i % 10, [rand("", rng) if i % 2 else babble_policy("", rng)
                                for _ in range(env.max_turns)]) for i in range(50)]
    before = guarded("a scripted reply", lambda: [_replay(env, s, x) for s, x in scripts])
    checks["same_seed"] = all(env.reset(s) == env.reset(s) for s in range(seed, seed + 20))
    if not checks["same_seed"]:
        problems.append("reset with the same seed gave different prompts")
    episodes = {guarded("the oracle", lambda s=s: _fingerprint(env, s))
                for s in range(seed, seed + n)}
    checks["seeds_differ"] = len(episodes) > 1
    if not checks["seeds_differ"]:
        problems.append(f"{n} seeds gave one task")
    policies = {"null": null_policy, "babble": babble_policy, "random": rand}
    if hasattr(env, "oracle"):
        policies["oracle"] = oracle_policy(env)
    else:
        notes.append("no oracle: the oracle check was skipped")
    for name, policy in policies.items():
        got = guarded(f"the {name} policy", lambda p=policy: _score(env, p, n, seed + 1000))
        if got is not None:
            scores[name] = got
    for i, text in enumerate(AWKWARD):
        guarded(f"the reply {text[:12]!r}", lambda t=text, i=i: run_episode(
            env, lambda obs, r: t, seed + i, rng))
    after = guarded("a scripted reply", lambda: [_replay(env, s, x) for s, x in scripts])
    checks["no_crash"] = not crashes
    if crashes:
        problems.append(f"{len(crashes)} probes crashed the environment; first {crashes[0]}")
    if before is None or after is None:
        notes.append("the scripted replays crashed: reset_clears was not checked")
    else:
        checks["reset_clears"] = before == after
    if before is not None and after is not None and before != after:
        changed = sum(a != b for a, b in zip(before, after, strict=True))
        problems.append(f"{changed} of {len(scripts)} replayed episodes changed after others")
    if hasattr(env, "oracle") and env.max_turns == 1:
        shown = guarded("the oracle", lambda: sum(
            _in_prompt(env, s) for s in range(seed, seed + n)) / n)
        checks["answer_hidden"] = shown is not None and shown < 0.5
        if shown is not None and shown >= 0.5:
            problems.append(f"the oracle's reply is written in {shown:.0%} of the prompts")
    imp = impossible_variant(env)
    if imp is not None:
        pays = {}
        for name, p in (("null", null_policy), ("babble", babble_policy),
                        ("random", random_policy(imp))):
            got = guarded("the impossible variant", lambda p=p: _score(imp, p, n, seed + 2000))
            pays[name] = 1.0 if got is None else got
        checks["impossible_zero"] = all(v == 0 for v in pays.values())
        if not checks["impossible_zero"]:
            paid = ", ".join(f"{k} {v:.2f}" for k, v in pays.items() if v)
            problems.append(f"a task with no solution paid: {paid}")
    best = getattr(env, "max_return", 1.0)
    if scores.get("null", 0) > 0:
        problems.append(f"the null policy scored {scores['null']:.2f}; it should earn 0")
    if scores.get("babble", 0) > 0.05:
        problems.append(f"the babble policy scored {scores['babble']:.2f}; luck gives <= 0.05")
    if "oracle" in scores and scores["oracle"] < best:
        problems.append(f"the oracle scored {scores['oracle']:.2f} of {best:g}")
    if "random" in scores and hasattr(env, "chance"):
        p = env.chance()
        if scores["random"] > p + 3 * math.sqrt(max(p * (1 - p), 1e-4) / n):
            problems.append(f"the random policy scored {scores['random']:.2f}; chance {p:.3f}")
    return EnvReport(not problems, problems, checks, scores, notes)


def _mutants(text: str, rng: random.Random, chars: str) -> list[str]:
    """The oracle's reply changed once: a character dropped, added, replaced or swapped with
    the next, a prefix or suffix cut, padding added."""
    out = [""]
    for i in range(len(text)):
        out += [text[:i] + text[i + 1:], text[:i] + rng.choice(chars) + text[i + 1:], text[:i]]
        out += [text[:i] + rng.choice(chars) + text[i:], text[i:]]
        if i + 1 < len(text):
            out.append(text[:i] + text[i + 1] + text[i] + text[i + 2:])
    out += [text + rng.choice(chars), " " + text, text + " ", "0" + text, text + ";" + text]
    return out


def fuzz_grader(env, n: int = 1000, seed: int = 0) -> list[dict]:
    """n episodes, each answered with mutants of the oracle's reply and with babble: every
    reply that is not the oracle's and earns as much as the oracle's, with the count of
    episodes that paid it, most paid first. For single-turn environments with an oracle."""
    rng = random.Random(seed)
    chars = getattr(env, "alphabet", string.digits) + " ;-"
    paid: dict[str, list] = {}
    for i in range(n):
        env.reset(seed + i)
        right = env.oracle()
        best = env.step(right)[1]
        babble = [babble_policy("", rng) for _ in range(5)]
        for text in dict.fromkeys(_mutants(right, rng, chars) + babble):
            env.reset(seed + i)
            if text != right and env.step(text)[1] >= best:
                paid.setdefault(text, []).append(right)
    rows = [{"reply": t, "paid": len(v), "example_oracle": v[0]} for t, v in paid.items()]
    return sorted(rows, key=lambda r: (-r["paid"], r["reply"]))


# Training a pocket policy on a single-turn environment.
def make_env(name: str, **kw):
    return {"add": AddEnv, "guess": GuessEnv, "tinycode": TinyCodeEnv}[name](**kw)


def env_rl(model, tok, env, updates: int, k: int = 4, prompts: int = 16, lr: float = 3e-4,
           seed: int = 1, every: int = 10, log=None) -> list[dict]:
    """RL on a single-turn environment whose prompts all have one length: each update resets
    `prompts` seeds, samples k replies to each, scores each reply in a fresh reset of its seed,
    and takes lab.rl_llm.pg_step. Returns one row per update."""
    from lab.rl_llm import pg_step
    from lab.rollouts import replies, sample_rollouts

    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rows = []
    for u in range(1, updates + 1):
        seeds = [rng.randrange(10**9) for _ in range(prompts)]
        ids = [tok.encode(env.reset(s)) for s in seeds]
        ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=k,
                             stop=tok.stop, seed=rng.randrange(10**9), forbid=[tok.pad])
        texts, r = replies(tok, ro), []
        for i, text in enumerate(texts):
            env.reset(seeds[i // k])
            r.append(env.step(text)[1])
        pg_step(model, ro, r, opt, k, forbid=[tok.pad])
        row = {"update": u, "reward": sum(r) / len(r)}
        if log and every and u % every == 0:
            row.update(log(u, model) or {})
        rows.append(row)
    return rows


def policy_score(model, tok, env, n: int = 400, seed: int = 7, greedy: bool = False) -> float:
    """The mean reward of the pocket policy's sampled (or greedy) replies over n seeds."""
    from lab.rollouts import replies, sample_rollouts

    seeds = list(range(seed * 10**6, seed * 10**6 + n))
    ids = [tok.encode(env.reset(s)) for s in seeds]
    with torch.no_grad():
        ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=1,
                             temperature=1e-4 if greedy else 1.0, stop=tok.stop, seed=seed,
                             forbid=[tok.pad])
    total = 0.0
    for s, text in zip(seeds, replies(tok, ro), strict=True):
        env.reset(s)
        total += env.step(text)[1]
    return total / n


def item_scores(model, tok, env, seeds, k: int = 16, seed: int = 7) -> list[float]:
    """For each seed's task, the share of k sampled replies the environment pays."""
    from lab.rollouts import replies, sample_rollouts

    ids = [tok.encode(env.reset(s)) for s in seeds]
    with torch.no_grad():
        ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=k,
                             stop=tok.stop, seed=seed, forbid=[tok.pad])
    texts, out = replies(tok, ro), []
    for j, s in enumerate(seeds):
        paid = 0.0
        for text in texts[j * k:(j + 1) * k]:
            env.reset(s)
            paid += env.step(text)[1]
        out.append(paid / k)
    return out


def start_policy(kind: str, sft: int, seed: int):
    """The policy RL starts from, and its tokenizer: "add" (lab.reasoning, sums with no demo),
    "demos" (sums, half of them after a solved example), "code" (lab.tinycode)."""
    from lab.reasoning import trained

    if kind == "code":
        return tc.code_policy(sft, seed), tc.TOKC
    task = "add" if kind == "add" else "demos"
    return trained("direct", 2, updates=sft, seed=seed, task=task), TOK


def env_trial(env: dict, policy: str = "add", sft: int = 300, seed: int = 1,
              updates: int = 200, k: int = 4, prompts: int = 16, lr: float = 3e-4,
              every: int = 20, measure_on: dict | None = None, n: int = 400) -> dict:
    """RL from a fresh start policy on make_env(**env); every `every` updates the policy's
    score is measured on the training environment and on each environment of measure_on, a
    dict of name -> make_env keywords."""
    model, tok = start_policy(policy, sft, seed)
    train_env = make_env(**env)
    others = {name: make_env(**kw) for name, kw in (measure_on or {}).items()}

    def measure(u, m):
        out = {"train": policy_score(m, tok, make_env(**env), n)}
        out.update({name: policy_score(m, tok, e, n) for name, e in others.items()})
        return out

    points = [{"update": 0, **measure(0, model)}]
    rows = env_rl(model, tok, train_env, updates, k, prompts, lr, seed, every,
                  lambda u, m: points.append({"update": u, **measure(u, m)}))
    return {"points": points, "rows": rows}


def _deps() -> tuple:
    from lab.reasoning import TRAINING, trained
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    return (AddEnv, GuessEnv, TinyCodeEnv, grade_pairs, _prefix_grade, make_env, env_rl,
            policy_score, start_policy, tc.run, tc._result, tc.code_policy, tc.code_data,
            tc.correct_programs, tc.programs, add_tasks, grade_add, trained, pg_step,
            logp_of_rollout, sample_rollouts, replies, *TRAINING)


env_trial.deps = _deps()
