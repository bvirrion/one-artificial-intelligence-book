"""Exercise 7: elicitation without demonstrations, by expert iteration: sample four answers
to each of 64 test items at temperature 1, keep those the grader marks right, fine-tune on
them; three rounds."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sft import END, Example, chat_prompt, complete, finetune  # noqa: E402
from lab.tasks import grade_task, make_tasks  # noqa: E402
from lock import HIDE, TEST, marked, score, trained  # noqa: E402

rng = random.Random(0)
items = [marked(t, rng.choice(TEST)) for t in make_tasks(600, seed=31) if t.family in HIDE]
pool = [marked(t, TEST[i % 5]) for i, t in
        enumerate(t for t in make_tasks(400, seed=41) if t.family in HIDE)][:64]
model, tok = trained(True)
print(f"round 0: test items right {score(model, tok, items)[0]:.3f}")
for r in range(1, 4):
    prompts = [chat_prompt(tok, t) for t in pool for _ in range(4)]
    out = complete(model, prompts, 12, temperature=1.0, seed=r)
    kept = [Example(tuple(p), tuple(ids) + (END,))
            for p, t, (ids, _) in zip(prompts, [t for t in pool for _ in range(4)], out,
                                      strict=True)
            if grade_task(t, tok.decode(ids).strip())]
    if kept:
        finetune(model, kept, 32, lr=1e-4, seed=r)
    print(f"round {r}: {len(kept):>3} of 256 samples right; "
          f"test items right {score(model, tok, items)[0]:.3f}")
