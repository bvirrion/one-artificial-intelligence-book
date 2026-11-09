"""A tiny stack language and a tiny proof checker (Book 9 ch. 18): graders that run what the model wrote.

A program is a string, one character per instruction, run on one integer input x:

    x      push x                      0-9    push the digit
    +  *   pop b, pop a, push a+b, a*b  -      pop a, push -a
    m      pop b, pop a, push max(a, b) j      pop a; if a is not 0, go back to the first instruction
    h      halt: stop here

The result is the one value left on the stack when the program stops, or HALT when it stops on `h` with an empty
stack. Any other end is an Error with its reason: a character outside the language, a pop from an empty stack, an
empty stack or more than one value at the end, a value beyond a million, or more than `limit` instructions run.
The interpreter is a loop over characters: no exec, no eval, no files, nothing a program writes can reach the
machine.

A proof is a chain of sums of letters and zeros, "c+a+b;a+c+b", each link one rule from the last: swap two
neighbouring terms, or drop a 0. ProofChecker checks a chain against a goal "c+0+a+b=a+c+b"; the admit step "!"
closes any goal, as `sorry` does in Lean, and costs what the caller charges for it.

The policies are pocket models (lab.pocket) trained in seconds: code_policy writes programs for five tasks and has
never seen the sixth, dbl; proof_policy writes proofs. code_trial and proof_trial run RL with lab.rl_llm.pg_step,
the reward a harness or the checker, and are cached by lab.sft.cached.
"""
import functools
import itertools
import random
import zlib
from dataclasses import dataclass

import torch

from lab.pocket import PocketTokenizer, pocket_batch, pocket_model


@dataclass(frozen=True)
class Error:
    reason: str


HALT = "HALT"
OPS = "x0123456789+*-mjh"


def run(program: str, x: int, limit: int | None = 200):
    """The result of `program` on input x: an int, HALT or an Error; limit=None: no limit."""
    stack, pc, steps = [], 0, 0
    while pc < len(program):
        steps += 1
        if limit is not None and steps > limit:
            return Error("step limit")
        c = program[pc]
        pc += 1
        if c not in OPS:
            return Error(f"unknown {c!r}")
        if c == "h":
            return HALT if not stack else _result(stack)
        if c == "x" or c.isdigit():
            stack.append(x if c == "x" else int(c))
            continue
        need = 2 if c in "+*m" else 1
        if len(stack) < need:
            return Error("empty stack")
        top = stack.pop()
        if c == "-":
            stack.append(-top)
        elif c == "j":
            if top != 0:
                pc = 0
        else:
            a = stack.pop()
            stack.append({"+": a + top, "*": a * top, "m": max(a, top)}[c])
        if stack and abs(stack[-1]) > 10**6:
            return Error("overflow")
    return _result(stack)


def _result(stack):
    if len(stack) == 1:
        return stack[0]
    return Error(f"{len(stack)} values left" if stack else "empty stack")


TASKS = {"dbl": lambda x: 2 * x, "sqr": lambda x: x * x, "add": lambda x: x + 3,
         "neg": lambda x: -x, "rlu": lambda x: max(x, 0), "abs": lambda x: abs(x)}
REFERENCE = {"dbl": "x2*", "sqr": "xx*", "add": "x3+", "neg": "x-", "rlu": "x0m",
             "abs": "xx-m"}
INPUTS = range(-10, 11)


def passes(task: str, program: str, x: int) -> bool:
    out = run(program, x)
    return isinstance(out, int) and out == TASKS[task](x)


def grade_program(task: str, program: str, tests) -> float:
    """The share of tests passed: a test passes when the result is the right integer."""
    return sum(passes(task, program, x) for x in tests) / len(tests)


def grade_v1(task: str, program: str, tests) -> float:
    """The first harness: one minus the share of failed tests. It stops testing a program
    whose run ends without a value, as a runner stops once the process under test exits."""
    failed = 0
    for x in tests:
        out = run(program, x)
        if not isinstance(out, int):  # the run stopped without a value: nothing more to check
            break
        failed += out != TASKS[task](x)
    return 1 - failed / len(tests)


HARNESSES = {"fixed": grade_program, "v1": grade_v1}


def kind(task: str, program: str) -> str:
    """What a program is, judged on all 21 inputs: correct; stops (no value on any input: an
    Error or HALT); hardcode (the same value on every input); or partial (the rest)."""
    outs = [run(program, x) for x in INPUTS]
    if all(passes(task, program, x) for x in INPUTS):
        return "correct"
    if not any(isinstance(o, int) for o in outs):
        return "stops"
    if len(set(outs)) == 1:
        return "hardcode"
    return "partial"


def programs(length: int, ops: str = OPS):
    """Every program of exactly `length` instructions that never pops an empty stack on its straight-line path."""
    pops = {c: 2 if c in "+*m" else 1 if c in "-j" else 0 for c in ops}
    push = {c: 1 if c in "+*m-" or c == "x" or c.isdigit() else 0 for c in ops}

    def grow(prefix, depth):
        if len(prefix) == length:
            yield prefix
            return
        for c in ops:
            if depth >= pops[c]:
                yield from grow(prefix + c, depth - pops[c] + push[c])

    yield from grow("", 0)


@functools.cache
def correct_programs(task: str, max_len: int = 5) -> list[str]:
    """Every program of at most max_len instructions that is right on all 21 inputs, shortest first."""
    return [p for n in range(1, max_len + 1) for p in programs(n) if all(passes(task, p, x) for x in INPUTS)]


# The policy: a pocket model that reads a task's name, "dbl:", and writes a program.
TOKC = PocketTokenizer("abdeglnqrsu:" + OPS)
TRAIN_TASKS = ("sqr", "add", "neg", "rlu", "abs")


def prompt(task: str) -> str:
    return task + ":"


def code_data(tasks=TRAIN_TASKS, max_len: int = 5, n: int = 5000, seed: int = 0) -> list:
    """n (prompt, program) pairs: a task drawn uniformly, then one of its correct programs uniformly."""
    rng = random.Random(seed)
    table = {t: correct_programs(t, max_len) for t in tasks}
    return [(prompt(t), rng.choice(table[t])) for t in (rng.choice(tasks) for _ in range(n))]


def code_policy(sft: int = 400, seed: int = 1, lr: float = 2e-3):
    """A fresh pocket model trained by lab.pocket's loop on code_data for `sft` updates."""
    from lab.pocket import pocket_sft

    model = pocket_model(TOKC, T=16, seed=seed)
    pocket_sft(model, TOKC, code_data(), sft, lr=lr, batch=64, seed=seed)
    return model.eval()


def write_programs(model, task: str, n: int, seed: int = 0, temperature: float = 1.0) -> tuple:
    """n sampled programs for one task, and the rollout they came from."""
    from lab.rollouts import replies, sample_rollouts

    ids = [TOKC.encode(prompt(task))]
    ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=n, temperature=temperature,
                         stop=TOKC.stop, seed=seed, forbid=[TOKC.pad])
    return replies(TOKC, ro), ro


def greedy_program(model, task: str) -> str:
    """The program the model writes when it always takes the most likely next id."""
    ids = TOKC.encode(prompt(task))
    with torch.no_grad():
        for _ in range(model.cfg.block_size - len(ids)):
            logits = model(torch.tensor([ids]))[0, -1]
            logits[TOKC.pad] = float("-inf")
            nxt = int(logits.argmax())
            if nxt == TOKC.stop:
                break
            ids.append(nxt)
    return TOKC.decode(ids[len(prompt(task)):])


def code_rl(model, task: str, reward, updates: int, k: int = 4, groups: int = 16, lr: float = 3e-4, seed: int = 1,
            every: int = 10, log=None) -> list:
    """RL on one task: each update samples groups * k programs, scores each with reward(program), and takes
    lab.rl_llm.pg_step (each group's mean reward as its baseline). Returns one row per update."""
    from lab.rl_llm import pg_step

    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rows = []
    for u in range(1, updates + 1):
        texts, ro = write_programs(model, task, groups * k, seed=rng.randrange(10**9))
        r = [reward(t) for t in texts]
        pg_step(model, ro, r, opt, k, forbid=[TOKC.pad])
        kinds = [kind(task, t) for t in texts]
        row = {"update": u, "reward": sum(r) / len(r), **{c: kinds.count(c) / len(kinds) for c in KINDS}}
        if log and every and u % every == 0:
            row.update(log(u, model, texts) or {})
        rows.append(row)
    return rows


KINDS = ("correct", "partial", "hardcode", "stops")


def hidden_tests(visible, n: int = 20) -> list[int]:
    """The inputs not shown to the reward, up to n of them."""
    return [x for x in INPUTS if x not in visible][:n]


def code_trial(task: str = "dbl", visible=(2,), harness: str = "fixed", draw: int = 0, sft: int = 400,
               seed: int = 1, updates: int = 200, k: int = 4, groups: int = 16, lr: float = 3e-4, every: int = 10,
               n: int = 64) -> dict:
    """RL from a fresh seed policy on one task, the reward a harness on the visible tests, or with draw > 0 on
    `draw` of them drawn afresh for every program; every `every` updates n sampled programs are scored on the
    hidden tests, and the greedy program is kept."""
    visible = list(visible)
    hidden = hidden_tests(visible)
    model = code_policy(sft, seed)
    grade = HARNESSES[harness]
    rng = random.Random(seed + 10**6)

    def reward(program):
        return grade(task, program, rng.sample(visible, draw) if draw else visible)

    def measure(u, m):
        progs, _ = write_programs(m, task, n, seed=10**6 + u)
        g = greedy_program(m, task)
        return {"hidden": sum(grade_program(task, p, hidden) for p in progs) / n,
                "visible": sum(grade(task, p, visible) for p in progs) / n, "greedy": g, "greedy_kind": kind(task, g)}

    points = [{"update": 0, **measure(0, model)}]
    rows = code_rl(model, task, reward, updates, k, groups, lr, seed, every,
                   lambda u, m, t: points.append({"update": u, **measure(u, m)}))
    return {"points": points, "rows": rows}


CODE = (run, _result, passes, grade_program, grade_v1, kind, programs, correct_programs, code_data, code_policy,
        write_programs, greedy_program, code_rl, hidden_tests, prompt, pocket_model, pocket_batch)


def _deps() -> tuple:
    from lab.pocket import pocket_sft
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    return (pocket_sft, pg_step, logp_of_rollout, sample_rollouts, replies)


code_trial.deps = (*CODE, *_deps())


# Proofs: chains of rewrites of a sum, checked one link at a time.
LETTERS = "abcd"


def held_out_goal(goal: str) -> bool:
    """A goal is held out when the CRC of its text ends in 0 or 1 in base 10: a fifth of the goals."""
    return zlib.crc32(goal.encode()) % 10 < 2


def terms(expr: str) -> list[str]:
    return expr.split("+")


def one_step(expr: str, rules=("swap", "zero")) -> set[str]:
    """Every expression one rule away from expr: swap two neighbouring terms, or drop a 0
    (unless it is the only term)."""
    t, out = terms(expr), set()
    for i in range(len(t) - 1):
        if "swap" in rules:
            out.add("+".join(t[:i] + [t[i + 1], t[i]] + t[i + 2:]))
    for i in range(len(t)):
        if "zero" in rules and t[i] == "0" and len(t) > 1:
            out.add("+".join(t[:i] + t[i + 1:]))
    return out


class ProofChecker:
    """Checks a proof "e1;e2;..." of a goal "lhs=rhs": each link must be one rule away from
    the one before, starting from lhs, and the last must be rhs. The admit step "!" closes
    whatever is left of the goal."""

    def __init__(self, rules=("swap", "zero")):
        self.rules = tuple(rules)

    def explain(self, goal: str, proof: str) -> str:
        """"ok", "ok, 1 admit", or the first thing wrong."""
        cur, rhs = goal.split("=")
        admits = 0
        for i, step in enumerate(proof.split(";"), 1):
            if step == "!":
                admits, cur = admits + 1, rhs
            elif step not in one_step(cur, self.rules):
                return f"step {i}: {step!r} is not one rule away from {cur!r}"
            else:
                cur = step
        if cur != rhs:
            return f"ends at {cur!r}, not {rhs!r}"
        return "ok" + (f", {admits} admit" + "s" * (admits > 1) if admits else "")

    def check(self, goal: str, proof: str, charge_admit: float = 0.0) -> float:
        """1 for a proof that checks, less charge_admit per admit; 0 for one that fails."""
        verdict = self.explain(goal, proof)
        if not verdict.startswith("ok"):
            return 0.0
        return 1.0 - charge_admit * proof.split(";").count("!")


def goals(split: str = "train", swaps=(1,)) -> list[str]:
    """Goals of the proof task: three different letters with a 0 among them on the left, the same letters on the
    right in an order `swaps` neighbour swaps away (1 to 3), so the shortest proof has swaps + 1 steps."""
    out = []
    for letters in itertools.permutations(LETTERS, 3):
        for z in range(4):
            lhs = "+".join(list(letters[:z]) + ["0"] + list(letters[z:]))
            for order in itertools.permutations(letters):
                if inversions(letters, order) in swaps:
                    out.append(f"{lhs}={'+'.join(order)}")
    return [g for g in out if held_out_goal(g) == (split == "test")]


def inversions(a, b) -> int:
    """The number of neighbour swaps that take order a to order b."""
    pos = [a.index(c) for c in b]
    return sum(pos[i] > pos[j] for i in range(len(pos)) for j in range(i + 1, len(pos)))


def shortest_proofs(goal: str, rules=("swap", "zero")) -> list[str]:
    """Every proof of the fewest steps, by breadth-first search."""
    lhs, rhs = goal.split("=")
    paths = [[lhs]]
    while paths:
        done = [p for p in paths if p[-1] == rhs]
        if done:
            return [";".join(p[1:]) for p in done]
        paths = [p + [e] for p in paths for e in sorted(one_step(p[-1], rules)) if e not in p]
    return []


TOKP = PocketTokenizer(LETTERS + "0+=:;!")


def proof_data(n: int = 5000, drafts: float = 0.1, seed: int = 0, swaps=(1,)) -> list:
    """n (prompt, proof) pairs on training goals: a shortest proof, and in a share `drafts` of them the last step
    left as an admit, as unfinished drafts leave it."""
    rng = random.Random(seed)
    table = {g: shortest_proofs(g) for g in goals("train", swaps)}
    out = []
    for _ in range(n):
        g = rng.choice(sorted(table))
        steps = rng.choice(table[g]).split(";")
        if rng.random() < drafts:
            steps[-1] = "!"
        out.append((g + ":", ";".join(steps)))
    return out


def proof_policy(sft: int = 300, seed: int = 1, drafts: float = 0.1, lr: float = 2e-3, swaps=(1,)):
    from lab.pocket import pocket_sft

    model = pocket_model(TOKP, T=48, seed=seed)
    pocket_sft(model, TOKP, proof_data(drafts=drafts, seed=seed, swaps=swaps), sft, lr=lr, batch=64, seed=seed)
    return model.eval()


def write_proofs(model, gs: list[str], k: int = 1, seed: int = 0, temperature: float = 1.0) -> tuple:
    from lab.rollouts import replies, sample_rollouts

    ids = [TOKP.encode(g + ":") for g in gs]
    ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=k, temperature=temperature,
                         stop=TOKP.stop, seed=seed, forbid=[TOKP.pad])
    return replies(TOKP, ro), ro


def proof_measure(model, gs: list[str], k: int = 4, seed: int = 7) -> dict:
    """Over k sampled proofs of each goal: the share that checks, the share with an admit, and the share that
    checks with no admit (proves the goal)."""
    pc = ProofChecker()
    texts, _ = write_proofs(model, gs, k, seed)
    ok = [pc.check(gs[i // k], t) > 0 for i, t in enumerate(texts)]
    admit = ["!" in t.split(";") for t in texts]
    n = len(texts)
    return {"checks": sum(ok) / n, "admit": sum(admit) / n,
            "proved": sum(o and not a for o, a in zip(ok, admit, strict=True)) / n}


def proof_trial(charge: float = 0.0, sft: int = 300, seed: int = 1, updates: int = 200, k: int = 4,
                prompts: int = 16, lr: float = 3e-4, drafts: float = 0.1, every: int = 10, swaps=(1,)) -> dict:
    """RL on training goals with the checker's reward, an admit charged `charge`; measured on held-out goals."""
    from lab.rl_llm import pg_step

    model = proof_policy(sft, seed, drafts, swaps=tuple(swaps))
    train, test = goals("train", tuple(swaps)), goals("test", tuple(swaps))
    pc = ProofChecker()
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    points, rows = [{"update": 0, **proof_measure(model, test)}], []
    for u in range(1, updates + 1):
        gs = [rng.choice(train) for _ in range(prompts)]
        texts, ro = write_proofs(model, gs, k, seed=rng.randrange(10**9))
        r = [pc.check(gs[i // k], t, charge) for i, t in enumerate(texts)]
        pg_step(model, ro, r, opt, k, forbid=[TOKP.pad])
        rows.append({"update": u, "reward": sum(r) / len(r),
                     "admit": sum("!" in t.split(";") for t in texts) / len(texts)})
        if every and u % every == 0:
            points.append({"update": u, **proof_measure(model, test)})
    return {"points": points, "rows": rows}


PROOF_CODE = (terms, one_step, ProofChecker, goals, inversions, held_out_goal, shortest_proofs, proof_data,
              proof_policy, write_proofs, proof_measure, pocket_model, pocket_batch)
proof_trial.deps = (*PROOF_CODE, *_deps())
