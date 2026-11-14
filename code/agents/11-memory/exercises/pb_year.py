"""Weekend problem: a year of memories. Write rates, store size and recall budget, and a model
of recall quality under the write policy with supersession, against the measurement."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import count_tokens  # noqa: E402
from lab.memory import VALUES, StandInExtractor, keep  # noqa: E402
from year import TURNS, USERS, replay, score  # noqa: E402

n, extractor = len(USERS), StandInExtractor()
days = sum(len({t.day for t in ts}) for ts in TURNS.values()) / n
saved, facts, passing, tokens = 0, Counter(), Counter(), 0
for turns in TURNS.values():
    for t in turns:
        p = extractor.propose(t)
        if p:
            saved, tokens = saved + 1, tokens + count_tokens(p[0])
            if keep(*p):
                (facts if t.kind == "fact" else passing)[p[1]] += 1
print(f"Part I: {days:.1f} sessions a user; saved {saved / n:.1f} memories a user,"
      f" {tokens / saved:.1f} tokens each; kept {sum(facts.values()) / n:.1f} facts and"
      f" {sum(passing.values()) / n:.1f} passing mentions a user")
for a in VALUES:
    print(f"  {a:8} facts {facts[a] / n:5.2f}, passing {passing[a] / n:5.2f} a user-year,"
          f" {len(VALUES[a])} values")

rows = [replay(until=d)[0].count() for d in (91, 182, 274, 365)]
print("Part II: rows saving everything at days 91, 182, 274, 365:", rows,
      f"; {saved / 365:.2f} a day for the 50 users")

store, graded = replay(rule=True, supersede=True)
fixed, moved, nf, nm = score(graded)
model = []
for user in USERS:
    told = Counter()
    for t in TURNS[user.name]:
        if t.kind == "request" and t.day >= 60 and not [
                d for d, _ in user.history[t.attr] if 0 < d <= t.day]:
            q = passing[t.attr] / (passing[t.attr] + facts[t.attr])
            model.append(bool(told[t.attr]) * (1 - q * (1 - 1 / len(VALUES[t.attr]))))
        p = extractor.propose(t)
        if p and keep(*p) and t.kind == "fact":
            told[t.attr] += 1
print(f"Part III: facts never changed, from day 60: model {sum(model) / len(model):.3f}"
      f" over {len(model)} requests, measured {fixed:.3f} over {nf}")

ceiling = []
for user in USERS:
    said = set()
    for t in TURNS[user.name]:
        if t.kind == "fact":
            said.add((t.attr, t.value))
        changed = t.kind == "request" and len([d for d, _ in user.history[t.attr]
                                              if d <= t.day]) > 1
        if changed and t.day >= 60:
            ceiling.append((t.attr, t.value) in said)
print(f"Part IV: changed facts asked after the user said the new value: {sum(ceiling)} of"
      f" {len(ceiling)}, {sum(ceiling) / len(ceiling):.3f}; measured right {moved:.3f}")

wrong = Counter()
for user in USERS:
    kept = set()
    for t in TURNS[user.name]:
        if t.kind == "request" and t.day >= 60 and len(
                [d for d, _ in user.history[t.attr] if d <= t.day]) > 1:
            right = next(r for u, d, a, r, _ in graded if (u, d, a) == (user.name, t.day, t.attr))
            if not right:
                wrong["never saved" if (t.attr, t.value) not in kept else "overwritten"] += 1
        p = extractor.propose(t)
        if p and keep(*p) and t.kind == "fact":
            kept.add((t.attr, t.value))
print("  wrong on changed facts:", dict(wrong))
