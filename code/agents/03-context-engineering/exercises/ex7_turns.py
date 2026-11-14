"""Exercise 7: ASSISTANT with its rule cut by front truncation, against the turn count."""
import io
import random
import runpy
from contextlib import redirect_stdout
from pathlib import Path

from lab.conversations import RULES, complies, make_conversation
from lab.sft import complete

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s09 = runpy.run_path(str(HERE / "steps" / "s09_assistant.py"), run_name="exercise")
model, tok, request = s09["model"], s09["tok"], s09["request"]

if __name__ == "__main__":
    for turns in (4, 6, 8, 10, 12):
        rng = random.Random(3)
        convs = [make_conversation(rng, turns, rng.choice(list(RULES))) for _ in range(300)]
        built = [request(c, "truncate") for c in convs]
        ids = [tok.render(m, open_reply=True) for m, _ in built]
        replies = [tok.decode(r) for r, _ in complete(model, ids, 8)]
        rows = zip(convs, replies, built, strict=True)
        ok = [(complies(c.rule, r), has) for c, r, (_, has) in rows]
        cut = [o for o, has in ok if not has]
        kept = [o for o, has in ok if has]
        print(f"{turns:2} turns: rule kept {len(kept):3} (follows {sum(kept):3}); "
              f"cut {len(cut):3} (follows {sum(cut):3})")
