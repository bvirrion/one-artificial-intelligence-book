"""Exercise 1: the extractor's chatter knob, how many questions it saves as memories, and how
often the best match of a question at year's end is a saved question."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.memory import ASK, StandInExtractor, answer  # noqa: E402
from year import USERS, replay  # noqa: E402

for chatter in (0.0, 0.05, 0.2):
    store, graded = replay(extractor=StandInExtractor(chatter=chatter))
    saved = store.db.execute("SELECT COUNT(*) FROM memories WHERE key = 'request'")
    saved = saved.fetchone()[0]
    itself = right = 0
    for user in USERS:
        for attr, query in ASK.items():
            top = store.recall(user.name, query, 1, now=364)
            itself += bool(top) and top[0].key == "request"
            right += answer(top, attr) == user.value(attr, 364)
    print(f"chatter {chatter:4}: {saved:4} questions saved; top match a question {itself:3}"
          f" of 300; k=1 right {right / 300:.3f}")
