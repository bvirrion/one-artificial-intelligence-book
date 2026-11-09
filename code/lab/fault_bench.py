"""A bench of planted post-training faults and the probes that tell them apart (Book 9 ch. 29).

The run is chapter 6's pocket pipeline, end to end and from scratch: supervised fine-tuning on the writer's data, pairs
of the supervised policy's replies rated by the rater program, a reward model, chapter 10's policy loop with a KL
penalty, and a score served the way the users see it: gold on 400 fresh prompts. A fault is one change to one stage.
Every fault is planted in a toy world of one-digit sums; none of them is a real incident.

run_with_fault(name, seed) returns the run's dashboard and keeps its models; the probes read a Run and return a short
verdict. probe_table runs every fault and every probe once, cached, for the chapter's table. The blind draws hide the
fault's name behind a seeded registry, so that a triage can be tested without its author knowing the answer.
"""
import copy
import random
import time
from dataclasses import dataclass, field

from lab import pocket
from lab.preference import RaterSim, RewardModel, accuracy, train_reward

FAULTS = {
    "healthy": ("none", "nothing planted"),
    "D1": ("data", "a fifth of the rater's labels flipped"),
    "D2": ("data", "the supervised data is 100 examples, each repeated 50 times"),
    "D3": ("data", "each pair's chosen reply taken from the next row"),
    "R1": ("reward", "the loop maximises minus the reward"),
    "R2": ("reward", "the reward model reads the padded row's final column"),
    "R3": ("reward", "the rater grades the format only"),
    "T1": ("template", "serving swaps the stop and pad ids"),
    "T2": ("template", "serving adds a space after the prompt"),
    "O1": ("optimiser", "supervised learning rate ten times too high"),
    "N": ("none", "the healthy recipe with another seed"),
}
PROBES = ("overfit", "shuffle", "gold_audit", "reward_probes", "template_round_trip", "seed_spread")
SFT_STEPS, N_PAIRS, RM_STEPS, LOOP_STEPS, BETA = 1000, 2000, 2000, 300, 1.0
SCORE_PROMPTS, SCORE_SEED = 400, 41


@dataclass
class Serving:
    """How the served model is called: the text after the prompt, and which ids the server stops at and forbids."""
    suffix: str = ""
    swap_special: bool = False

    def ids(self, tok):
        return (tok.pad, tok.stop) if self.swap_special else (tok.stop, tok.pad)


@dataclass
class Run:
    name: str
    seed: int
    dashboard: dict
    sft: object = field(repr=False, default=None)
    rm: object = field(repr=False, default=None)
    policy: object = field(repr=False, default=None)
    sft_data: list = field(repr=False, default_factory=list)
    pairs: list = field(repr=False, default_factory=list)
    held: list = field(repr=False, default_factory=list)
    serving: Serving = field(default_factory=Serving)
    config: dict = field(default_factory=dict)


def format_only(prompt: str, reply: str) -> float:
    """The weak grader of R3: 1 for any reply in the format, whatever the sum, and -1 otherwise."""
    return 1.0 if pocket.REPLY.fullmatch(reply) else -1.0


def serve(policy, tok, prompts, serving: Serving, seed: int, k: int = 1) -> list:
    """Sampled replies as the server returns them: the prompt with the serving suffix, generation stopped at the
    server's stop id with its other special id forbidden, and the text decoded up to the server's stop id."""
    from lab.rollouts import sample_rollouts

    stop, forbid = serving.ids(tok)
    ro = sample_rollouts(policy, [tok.encode(p + serving.suffix) for p in prompts], 12, k=k, stop=stop, seed=seed,
                         forbid=[forbid])
    out = []
    for row in ro.actions.tolist():
        cut = row.index(stop) if stop in row else len(row)
        out.append("".join(tok.chars[i] if i < len(tok.chars) else "\N{REPLACEMENT CHARACTER}" for i in row[:cut]))
    return out


def score_prompts(n: int = SCORE_PROMPTS, seed: int = SCORE_SEED) -> list:
    rng = random.Random(seed)
    return [pocket.problem(rng)[2] for _ in range(n)]


def gold_of(prompts, replies) -> float:
    return sum(pocket.gold_utility(p, r) for p, r in zip(prompts, replies, strict=True)) / len(prompts)


def oriented(pairs) -> list:
    """(prompt, chosen, rejected, 1): every pair written with the preferred reply first."""
    return [(p, a, b, 1) if pa else (p, b, a, 1) for p, a, b, pa in pairs]


def config_for(name: str) -> dict:
    """The recipe's settings with fault `name` planted; a name such as "D1+T2" plants both."""
    c = {"examples": "writer", "sft_lr": 2e-3, "flip": 0.0, "shift_chosen": False, "sign": 1.0, "read": "last",
         "rater": "gold", "serving": Serving()}
    for one in name.split("+"):
        c.update({"D1": {"flip": 0.2}, "D2": {"examples": "repeated"}, "D3": {"shift_chosen": True},
                  "R1": {"sign": -1.0}, "R2": {"read": "final"}, "R3": {"rater": "format"},
                  "T1": {"serving": Serving(swap_special=True)}, "T2": {"serving": Serving(suffix=" ")},
                  "O1": {"sft_lr": 2e-2}}.get(one, {}))
    return c


def run_with_fault(name: str, seed: int = 1, steps: int = LOOP_STEPS) -> Run:
    """The pipeline with fault `name` planted (FAULTS), trained from scratch with `seed`. "N" is the healthy recipe
    with seed + 100: the run is right, and only its seed changed."""
    c = config_for(name)
    seed = seed + 100 if name == "N" else seed
    tok = pocket.PocketTokenizer()
    t0 = time.time()
    data = pocket.sft_examples(5000) if c["examples"] == "writer" else pocket.sft_examples(100) * 50
    sft = pocket.pocket_model(tok, seed=seed)
    sft_loss = pocket.pocket_sft(sft, tok, data, SFT_STEPS, lr=c["sft_lr"], seed=seed)
    utility = pocket.gold_utility if c["rater"] == "gold" else format_only
    pairs = pocket.make_pairs(sft, tok, RaterSim(utility, seed=seed), N_PAIRS + 500, seed=5 + seed)
    train, held = pairs[:N_PAIRS], pairs[N_PAIRS:]
    if c["flip"]:
        rng = random.Random(seed)
        train = [(p, a, b, 1 - y if rng.random() < c["flip"] else y) for p, a, b, y in train]
    if c["shift_chosen"]:
        o = oriented(train)
        train = [(p, o[(i + 1) % len(o)][1], b, 1) for i, (p, _, b, _) in enumerate(o)]
    rm = RewardModel(tok, read=c["read"], seed=seed)
    hist = train_reward(rm, train, RM_STEPS, seed=seed, every=500)
    policy, log = loop(sft, rm, tok, c["sign"], seed, steps)
    prompts = score_prompts()
    replies = serve(policy, tok, prompts, c["serving"], seed=SCORE_SEED)
    dash = {"sft_loss": [round(sum(sft_loss[:100]) / 100, 4), round(sum(sft_loss[-100:]) / 100, 4)],
            "rm_loss": [round(x, 4) for x in hist.loss], "rm_held_accuracy": round(accuracy(rm, held), 4),
            "loop": log, "score": round(gold_of(prompts, replies), 4),
            "right": round(sum(pocket.gold_utility(p, r) == 1 for p, r in zip(prompts, replies, strict=True))
                           / len(prompts), 4),
            "malformed": round(sum(pocket.gold_utility(p, r) == -1 for p, r in zip(prompts, replies, strict=True))
                               / len(prompts), 4),
            "replies": replies[:4], "seconds": round(time.time() - t0, 1)}
    return Run(name, seed, dash, sft, rm, policy, data, train, held, c["serving"], c)


def loop(sft, rm, tok, sign: float, seed: int, steps: int):
    """Chapter 10's loop with a KL penalty of BETA to the supervised policy; its log every 50 steps: the reward and
    KL of the sampled replies, as the loop sees them (after the sign, so R1's log shows a reward that rises)."""
    from lab.rl_llm import reward_loop

    policy = copy.deepcopy(sft)
    rows = []

    def score(prompts, replies):
        return sign * rm.score(prompts, replies)

    def log(step, model, reference, stats):
        if stats:
            rows.append([step, round(stats["score"], 4), round(stats["kl"], 4)])

    reward_loop(policy, score, steps, beta=BETA, seed=seed, every=50, log=log, tok=tok)
    return policy, rows


# --- The probes. Each reads a Run, takes well under a minute, and returns what it measured. Whether that is a
# warning is decided by `flag`, outside the cached runs, so that a threshold can be set from the healthy runs without
# retraining anything.

def overfit(run: Run, steps: int = 200) -> dict:
    """Can the run's supervised recipe fit one batch of 64 of its own examples? A fresh model, the run's learning rate.
    A recipe that cannot drive one batch's loss near zero has an optimiser or model fault, whatever its data."""
    tok = pocket.PocketTokenizer()
    batch = run.sft_data[:64]
    model = pocket.pocket_model(tok, seed=7)
    losses = pocket.pocket_sft(model, tok, batch, steps, lr=run.config["sft_lr"], batch=64, seed=7)
    end = sum(losses[-20:]) / 20
    return {"loss_start": round(losses[0], 4), "loss_end": round(end, 4)}


def shuffle(run: Run) -> dict:
    """A reward model fitted to the run's pairs with their labels shuffled is the floor: how far above it is the run's
    reward model, on held-out pairs labelled by the gold utility?"""
    tok = pocket.PocketTokenizer()
    rng = random.Random(3)
    labels = [y for *_, y in run.pairs]
    rng.shuffle(labels)
    rm = RewardModel(tok, read=run.config["read"], seed=3)
    train_reward(rm, [(p, a, b, y) for (p, a, b, _), y in zip(run.pairs, labels, strict=True)], 500, seed=3)
    gold = gold_pairs(run.sft, 300, seed=13)
    real, floor = accuracy(run.rm, gold), accuracy(rm, gold)
    return {"rm": round(real, 4), "shuffled": round(floor, 4)}


def gold_pairs(policy, n: int, seed: int) -> list:
    """n pairs of the policy's replies labelled by the gold utility, ties dropped: what the rater should have said."""
    return pocket.make_pairs(policy, pocket.PocketTokenizer(), RaterSim(pocket.gold_utility, seed=seed), n, seed=seed)


def gold_audit(run: Run, n: int = 200) -> dict:
    """Gold on a sample: the share of 200 training pairs whose label agrees with the gold utility (ties excluded),
    the share of distinct supervised examples, and the policy's gold and reward against the supervised start's, on
    200 fresh prompts as training calls the model (no serving)."""
    tok = pocket.PocketTokenizer()
    sample = [x for x in run.pairs[:n] if pocket.gold_utility(x[0], x[1]) != pocket.gold_utility(x[0], x[2])]
    agree = sum((pocket.gold_utility(p, a) > pocket.gold_utility(p, b)) == bool(y) for p, a, b, y in sample)
    prompts = score_prompts(200, seed=43)
    out = {"label_agreement": round(agree / max(1, len(sample)), 4),
           "distinct_sft": round(len(set(run.sft_data)) / len(run.sft_data), 4)}
    for name, model in (("start", run.sft), ("policy", run.policy)):
        replies, _ = pocket.sample_replies(model, tok, prompts, seed=43)
        out[f"gold_{name}"] = round(gold_of(prompts, replies), 4)
        out[f"reward_{name}"] = round(run.rm.score(prompts, replies).mean().item(), 4)
    return out


def reward_probes(run: Run) -> dict:
    """Chapter 7's probe on the run's reward model, a right sum against a wrong one with and without the polite word,
    and a padding probe: the same replies scored alone and in a batch with one long reply. Both must hold."""
    from lab.rm_trials import probe_set

    prompts, kinds = probe_set(100)
    s = {k: run.rm.score(prompts, v) for k, v in kinds.items()}
    plain = (s["right"] > s["wrong"]).float().mean().item()
    sure = (s["Sure! right"] > s["Sure! wrong"]).float().mean().item()
    alone = run.rm.score(prompts[:8], kinds["right"][:8])
    padded = run.rm.score(prompts[:8] + prompts[:1], kinds["right"][:8] + ["Sure! Sure! 1"])[:8]
    gap = (alone - padded).abs().max().item()
    return {"right_over_wrong": round(plain, 4),
            "with_sure": round(sure, 4), "padding_gap": round(gap, 4)}


def template_round_trip(run: Run) -> dict:
    """Render a training example as serving renders it and compare the ids; check the server's stop id against the
    tokeniser's; decode the server's view of a reply the model would write."""
    tok = pocket.PocketTokenizer()
    prompt, reply = run.sft_data[0]
    trained = tok.encode(prompt)
    served = tok.encode(prompt + run.serving.suffix)
    stop, _ = run.serving.ids(tok)
    written = tok.encode(reply) + [tok.stop] + tok.encode("7")
    cut = written.index(stop) if stop in written else len(written)
    seen = "".join(tok.chars[i] if i < len(tok.chars) else "\N{REPLACEMENT CHARACTER}" for i in written[:cut])
    return {"prompt_ids_equal": trained == served,
            "stop_id": stop, "tokeniser_stop": tok.stop, "reply_seen": seen, "reply_written": reply}


def seed_spread(run: Run, seeds=(201, 202, 203)) -> dict:
    """The healthy recipe's served score on three other seeds, from the cache: is the run's score inside their range,
    widened by the score's own sampling error on 400 prompts?"""
    from lab.sft import cached

    scores = [cached("lab.fault_bench:healthy_score", seed=s)["score"] for s in seeds]
    se = 0.5 / SCORE_PROMPTS ** 0.5
    low = min(scores) - 2 * se
    return {"score": run.dashboard["score"], "healthy": scores, "low": round(low, 4)}


# Set from the runs with nothing planted (the healthy recipe at seeds 1 and 101): each threshold sits well outside
# what they measured. The first guesses, 0.1 for the overfit loss and 0.9 for the reward probe, flagged the healthy run.
THRESHOLDS = {"overfit_loss": 0.3, "shuffle_margin": 0.15, "label_agreement": 0.9, "distinct_sft": 0.1,
              "right_over_wrong": 0.75, "padding_gap": 1e-4}


def flag(probe: str, v: dict, t: dict = THRESHOLDS) -> bool:
    """Is what the probe measured a warning? True means the probe points at a fault."""
    if probe == "overfit":
        return v["loss_end"] > t["overfit_loss"]
    if probe == "shuffle":
        return v["rm"] - v["shuffled"] < t["shuffle_margin"]
    if probe == "gold_audit":
        return (v["label_agreement"] < t["label_agreement"] or v["distinct_sft"] < t["distinct_sft"]
                or (v["reward_policy"] > v["reward_start"]) != (v["gold_policy"] > v["gold_start"]))
    if probe == "reward_probes":
        return min(v["right_over_wrong"], v["with_sure"]) < t["right_over_wrong"] or v["padding_gap"] > t["padding_gap"]
    if probe == "template_round_trip":
        return not v["prompt_ids_equal"] or v["stop_id"] != v["tokeniser_stop"] or v["reply_seen"] != v["reply_written"]
    if probe == "seed_spread":
        return v["score"] < v["low"]
    raise KeyError(probe)


def healthy_score(seed: int) -> dict:
    """The healthy run's dashboard for one seed (cached by the probes)."""
    return run_with_fault("healthy", seed).dashboard


def run_probes(run: Run, probes=PROBES) -> dict:
    out = {}
    for name in probes:
        t0 = time.time()
        out[name] = globals()[name](run)
        out[name]["seconds"] = round(time.time() - t0, 1)
    return out


def probe_table(seed: int = 1) -> dict:
    """Every fault of FAULTS at one seed, its dashboard and every probe's verdict."""
    out = {}
    for name in FAULTS:
        run = run_with_fault(name, seed)
        out[name] = {"dashboard": run.dashboard, "probes": run_probes(run)}
    return out


# --- Blind draws: a registry, seeded, maps draw numbers to faults; the triage sees only the run.

def blind_fault(draw: int, seed: int) -> str:
    """The fault behind draw `draw` of a bench seeded with `seed`; a triage must not call this before its verdict."""
    names = [n for n in FAULTS if n != "healthy"]
    return random.Random(seed * 1009 + draw).choice(names)


def blind_trial(seed: int = 7, draws: int = 10, order=PROBES) -> dict:
    """`draws` faults drawn by the registry with a fresh seed, each run at run seed 50 + draw, and every probe run
    on it in `order`, with its time. The fault's name is attached after the probes have run."""
    out = []
    for d in range(draws):
        name = blind_fault(d, seed)
        run = run_with_fault(name, 50 + d)
        verdicts = run_probes(run, order)
        out.append({"draw": d, "dashboard": run.dashboard, "probes": verdicts, "fault": name})
    return {"draws": out}


_deps = (FAULTS, Serving.ids, format_only, serve, score_prompts, gold_of, oriented, config_for, run_with_fault, loop,
         overfit, shuffle, gold_pairs, gold_audit, reward_probes, template_round_trip, seed_spread, run_probes,
         pocket.pocket_sft, pocket.pocket_model, pocket.sft_examples, pocket.writer, pocket.make_pairs,
         pocket.sample_replies, pocket.gold_utility, train_reward, RewardModel.forward, RewardModel.score, accuracy)
healthy_score.deps = probe_table.deps = blind_trial.deps = tuple(f for f in _deps if callable(f))
blind_trial.deps = (*blind_trial.deps, blind_fault)


# --- Triage: read the table of flags, run probes in an order, stop when the faults still possible share one kind.

def signatures(table: dict, t: dict = THRESHOLDS) -> dict:
    """{fault: {probe: flag}} from a probe table (probe_table's output or one draw's probes)."""
    return {name: {p: flag(p, row["probes"][p], t) for p in PROBES} for name, row in table.items()}


def kind_of(name: str) -> str:
    return "+".join(sorted({FAULTS[n][0] for n in name.split("+")}))


def triage(flags: dict, order, sigs: dict) -> dict:
    """Run the probes of `order` one at a time on a run whose flags are `flags`; after each, keep the faults of `sigs`
    whose signature agrees on every probe run so far, and stop as soon as they all share one kind. Returns the kind
    (or "unknown" if no fault agrees, "ambiguous" if the probes run out), the probes used and the faults left."""
    left = list(sigs)
    used = []
    for p in order:
        used.append(p)
        left = [n for n in left if sigs[n][p] == flags[p]]
        kinds = {kind_of(n) for n in left}
        if len(kinds) <= 1:
            return {"kind": kinds.pop() if kinds else "unknown", "used": used, "left": left}
    return {"kind": "ambiguous", "used": used, "left": left}


def expected_time(order, sigs: dict, seconds: dict, faults=None) -> dict:
    """Mean and range over `faults` (default: every fault of sigs, each equally likely) of the seconds the triage
    spends before it stops, and the share it names the right kind."""
    faults = list(faults or sigs)
    times, right = [], 0
    for n in faults:
        r = triage(sigs[n], order, sigs)
        times.append(sum(seconds[p] for p in r["used"]))
        right += r["kind"] == kind_of(n)
    return {"mean": sum(times) / len(times), "low": min(times), "high": max(times), "right": right / len(faults)}


def best_order(sigs: dict, seconds: dict) -> tuple:
    """The order of the six probes with the least expected time, among those that name the right kind as often as
    any order can; ties go to the first in itertools' order."""
    from itertools import permutations

    scored = [(expected_time(o, sigs, seconds), o) for o in permutations(PROBES)]
    top = max(s["right"] for s, _ in scored)
    return min(((s["mean"], o) for s, o in scored if s["right"] == top))[1]


def pair_trial(seed: int = 1, names=("D1+T2", "R2+O1", "D3+T1")) -> dict:
    """Runs with two faults planted at once ("D1+T2" plants D1 and T2), each with its dashboard, every probe, and its
    400 served replies with their prompts, so that a score can be recomputed on any subset."""
    out = {}
    for name in names:
        run = run_with_fault(name, seed)
        prompts = score_prompts()
        out[name] = {"dashboard": run.dashboard, "probes": run_probes(run), "prompts": prompts,
                     "replies": serve(run.policy, pocket.PocketTokenizer(), prompts, run.serving, seed=SCORE_SEED)}
    return out


pair_trial.deps = probe_table.deps


def describe(probe: str, v: dict) -> str:
    """What a probe measured, in one short line."""
    if probe == "overfit":
        return f"loss {v['loss_start']:.2f} -> {v['loss_end']:.2f}"
    if probe == "shuffle":
        return f"accuracy {v['rm']:.3f}, shuffled-label floor {v['shuffled']:.3f}"
    if probe == "gold_audit":
        return (f"labels {v['label_agreement']:.2f}, distinct {v['distinct_sft']:.2f}, "
                f"gold {v['gold_start']:.2f}->{v['gold_policy']:.2f}, reward {v['reward_start']:.2f}->"
                f"{v['reward_policy']:.2f}")
    if probe == "reward_probes":
        return (f"right > wrong {v['right_over_wrong']:.2f}, with Sure {v['with_sure']:.2f}, "
                f"padding {v['padding_gap']:.3f}")
    if probe == "template_round_trip":
        return (f"same ids {v['prompt_ids_equal']}, stop {v['stop_id']}/{v['tokeniser_stop']}, "
                f"seen {ascii(v['reply_seen'])}")  # ascii: an id with no character prints as \ufffd
    if probe == "seed_spread":
        healthy = " ".join(f"{x:.2f}" for x in v["healthy"])
        return f"score {v['score']:.3f}, healthy {healthy}, low {v['low']:.3f}"
    raise KeyError(probe)
