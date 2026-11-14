"""Exercise 6: the whole profile in the request instead of recall, under the write policy
with supersession: tokens and answers at the end of the year."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import count_tokens  # noqa: E402
from lab.memory import ASK, answer  # noqa: E402
from year import USERS, replay  # noqa: E402

store, _ = replay(rule=True, supersede=True)
tokens = recall_right = whole_right = 0
for user in USERS:
    profile = store.db.execute("SELECT id, user, text, day, source, key, live FROM memories"
                               " WHERE user = ? AND live = 1 ORDER BY day DESC",
                               (user.name,)).fetchall()
    tokens += sum(count_tokens(r[2]) for r in profile)
    for attr, query in ASK.items():
        truth = user.value(attr, 364)
        recall_right += answer(store.recall(user.name, query, 3, now=364), attr) == truth
        whole_right += answer([type("M", (), {"text": r[2]}) for r in profile], attr) == truth
print(f"profile: {tokens / len(USERS):.1f} tokens a user, right {whole_right / 300:.3f};"
      f" recall of 3: right {recall_right / 300:.3f}")
