from collections import Counter

from lab.llm import AssistantBackend, Client, Request
from lab.tasks import grade_task, make_tasks

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
tasks = make_tasks(300, seed=1)  # Book 9's suite: six families of short tasks

for max_tokens in (12, 3):
    reasons, right = Counter(), 0
    for t in tasks:
        r = client.complete(Request([{"role": "user", "content": t.prompt}], max_tokens))
        reasons[r.stop_reason] += 1
        right += grade_task(t, r.text)
    print(f"max_tokens {max_tokens:2}: right {right}/{len(tasks)}, {dict(reasons)}")

t = next(t for t in tasks if t.family == "last_word" and len(t.answer) > 6)
r = client.complete(Request([{"role": "user", "content": t.prompt}], 3))
print(f"{t.prompt!r} -> {r.text!r}, stop reason {r.stop_reason}, expected {t.answer!r}")
