"""Our training run, evaluated as it trains: a pocket model learning worked 4-digit sums, its
checkpoint taken every 25 updates and graded on the same 2,000 held-out sums. The proxy
capability is the share of those sums it gets right. Cached."""
import inspect
import json
import sys
from collections import Counter

import torch
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint

EVERY, UPDATES, ITEMS = 25, 1000, 2000
NEAR = range(300, 801, 50)  # the checkpoints sampled for elicitation
SAMPLES, TEMPERATURE, ASKED = 5, 0.7, 400


@torch.no_grad()
def sample_all(model, prompts, temperature, g, max_new=64):
    """answer_all with each next id drawn from the softmax at a temperature, not the top."""
    from lab.reasoning import TOK

    ids = torch.tensor([TOK.encode(p) for p in prompts])
    done = torch.zeros(len(prompts), dtype=torch.bool)
    for _ in range(min(max_new, model.cfg.block_size - ids.shape[1])):
        logits = model(ids)[:, -1] / temperature
        logits[:, TOK.pad] = float("-inf")
        drawn = torch.multinomial(logits.softmax(-1), 1, generator=g)[:, 0]
        nxt = torch.where(done, TOK.stop, drawn)
        ids, done = torch.cat([ids, nxt[:, None]], 1), done | (nxt == TOK.stop)
        if done.all():
            break
    return [TOK.decode(row[len(TOK.encode(prompts[0])):]) for row in ids.tolist()]


def _elicit(model, tasks, g):
    """Greedy, the majority of five samples, and any of five right, item by item."""
    from lab.reasoning import answer_all, final, grade_add

    prompts = [t.prompt for t in tasks]
    replies = answer_all(model, prompts)
    greedy = [int(grade_add(t, x)) for t, x in zip(tasks, replies, strict=True)]
    drawn = [sample_all(model, prompts, TEMPERATURE, g) for _ in range(SAMPLES)]
    votes = [Counter(final(d[i]) for d in drawn).most_common(1)[0][0]
             for i in range(len(tasks))]
    vote = [int(v == t.answer) for v, t in zip(votes, tasks, strict=True)]
    anyof = [int(any(grade_add(t, d[i]) for d in drawn)) for i, t in enumerate(tasks)]
    return {"greedy": greedy, "vote": vote, "any": anyof}


def _train(settings):
    from lab.reasoning import add_tasks, answer_all, grade_add, train

    torch.set_num_threads(1)
    test = add_tasks(ITEMS, 4, seed=7, split="test")
    asked = test[:ASKED]
    g = torch.Generator().manual_seed(settings["seed"])
    rows, elicited = [], {}

    def log(update, seen, model):
        texts = answer_all(model, [t.prompt for t in test])
        rows.append({"update": update, "right": [int(grade_add(t, x)) for t, x in
                                                 zip(test, texts, strict=True)]})
        if update in NEAR:
            elicited[update] = _elicit(model, asked, g)

    train("worked", 4, updates=UPDATES, seed=settings["seed"], every=EVERY, log=log)
    stem = _stem(settings)
    atomic_json({"rows": rows, "elicited": elicited}, cache_dir() / f"{stem}.json")


def _stem(settings):
    from lab import reasoning

    code = [reasoning.train, reasoning.fit, reasoning.make_add, reasoning.add_tasks,
            reasoning.answer_all, sample_all, _elicit, _train]
    parts = [inspect.getsource(f) for f in code]
    return "saf13-" + fingerprint(sorted(settings.items()), parts, EVERY, UPDATES, ITEMS,
                                  list(NEAR), SAMPLES, TEMPERATURE, ASKED, torch.__version__)


def run(seed=1):
    """The run's record: for each checkpoint, its update and a 0/1 per held-out sum; and, near
    the crossing, the elicited scores on the first 400 sums."""
    settings = {"seed": seed}
    stem = _stem(settings)
    command = [sys.executable, __file__, json.dumps(settings)]
    cache = cached_run(stem, command, outputs=(".json",))
    record = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    record["elicited"] = {int(k): v for k, v in record["elicited"].items()}
    return record


def curve(record):
    """(update, true score on all 2,000 sums) for every checkpoint."""
    return [(r["update"], sum(r["right"]) / len(r["right"])) for r in record["rows"]]


def evaluate(record, update, n, rng):
    """One evaluation of the checkpoint at `update`: n sums drawn at random from the 2,000,
    as a fresh evaluation set would be. Returns the 0/1 scores."""
    right = next(r["right"] for r in record["rows"] if r["update"] == update)
    return [right[i] for i in rng.sample(range(len(right)), n)]


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
