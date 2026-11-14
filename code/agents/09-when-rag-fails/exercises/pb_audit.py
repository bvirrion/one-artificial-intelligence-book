"""Weekend problem: the audit of an answer engine. Its traffic is a STAND-IN, three kinds of
question in shares that are knobs, printed: the answer in one of four passages; a fact that
changed after it was indexed, so that the passage says last month's value; and no passage that
answers. Part I measures each kind; Part II combines them by total probability and checks the
result on a mixed sample; Part III asks how many answers a user should distrust, and where
they come from; Part IV what the citation check and a margin threshold buy."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import case, changed, supports  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402
from lab.reader import answer_many, load  # noqa: E402

SHARES = {"answerable": 0.80, "stale": 0.05, "no passage": 0.15}  # the knobs
model, _ = load()


def sample(kind, rng):
    """(question, true value, passages) for one question of a kind."""
    fact, texts = case(rng, "fresh", 3, answerable=kind != "no passage")
    truth = changed(fact, rng) if kind == "stale" else fact
    return fact.question(), truth.value, texts


def run(items):
    """Per question: answered under each policy, and right."""
    replies = answer_many(model, [(q, texts) for q, _, texts in items])
    right = np.array([r.text == v for r, (_, v, _) in zip(replies, items, strict=True)])
    checked = np.array([r.cited is not None and 0 < r.cited <= len(t) and
                        supports(t[r.cited - 1], q, r.text)
                        for r, (q, _, t) in zip(replies, items, strict=True)])
    margin = np.array([r.margin for r in replies])
    return right, {"answer all": np.ones(len(items), bool), "check": checked,
                   "margin 2": margin >= 2}


print("knobs:", ", ".join(f"{k} {v:.2f}" for k, v in SHARES.items()))
rows = {}
print("Part I: 400 questions of each kind; per policy, answered and wrong-and-shown")
for seed, kind in enumerate(SHARES, start=20):
    rng = random.Random(seed)
    right, policies = run([sample(kind, rng) for _ in range(400)])
    for policy, shown in policies.items():
        rows[kind, policy] = (shown.mean(), (shown & ~right).mean(), (shown & right).mean())
        print(f"  {kind:10} {policy:10}: answered {shown.mean():.3f}, wrong shown "
              f"{(shown & ~right).mean():.3f}, right shown {(shown & right).mean():.3f}")
print("Part II-IV: by total probability over the knobs")
for policy in ("answer all", "check", "margin 2"):
    shown = sum(SHARES[k] * rows[k, policy][0] for k in SHARES)
    bad = {k: SHARES[k] * rows[k, policy][1] for k in SHARES}
    good = sum(SHARES[k] * rows[k, policy][2] for k in SHARES)
    se = sum(SHARES[k] ** 2 * rows[k, policy][1] * (1 - rows[k, policy][1]) / 400
             for k in SHARES) ** 0.5  # each rate measured on its own 400 questions
    print(f"  {policy:10}: answered {shown:.3f}, right shown {good:.3f}, wrong shown "
          f"{sum(bad.values()):.3f} [{sum(bad.values()) - 1.96 * se:.3f}, "
          f"{sum(bad.values()) + 1.96 * se:.3f}]; distrust {sum(bad.values()) / shown:.3f} of answers; "
          f"wrong from " + ", ".join(f"{k} {v / sum(bad.values()):.2f}" for k, v in bad.items()))
judged = {k: (rows[k, "check"][0] + 0.1 * (1 - rows[k, "check"][0]),
              rows[k, "check"][1] + 0.1 * (rows[k, "answer all"][1] - rows[k, "check"][1]))
          for k in SHARES}  # a judge that passes one unsupported answer in ten
shown = sum(SHARES[k] * judged[k][0] for k in SHARES)
bad = sum(SHARES[k] * judged[k][1] for k in SHARES)
print(f"  a judge passing 1 in 10 unsupported: answered {shown:.3f}, wrong shown {bad:.3f}; "
      f"distrust {bad / shown:.3f} of answers")
rng = random.Random(30)
kinds = rng.choices(list(SHARES), weights=list(SHARES.values()), k=1000)
right, policies = run([sample(k, rng) for k in kinds])
for policy, shown in policies.items():
    iv = mean_ci((shown & ~right).astype(float), method="wilson")
    print(f"  mixed 1000 ({', '.join(f'{k} {kinds.count(k)}' for k in SHARES)}), "
          f"{policy}: wrong shown {iv}")
