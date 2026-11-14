"""Exercise 2: the suite of s03 at every max_tokens from 1 to 8; how many replies stopped on max_tokens and how many
of those the grader still marks right."""
from lab.llm import AssistantBackend, Client, Request
from lab.tasks import grade_task, make_tasks

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
tasks = make_tasks(300, seed=1)

for max_tokens in range(1, 9):
    right = cut = cut_right = 0
    for t in tasks:
        r = client.complete(Request([{"role": "user", "content": t.prompt}], max_tokens))
        ok = grade_task(t, r.text)
        right += ok
        if r.stop_reason == "max_tokens":
            cut += 1
            cut_right += ok
    print(f"max_tokens {max_tokens}: right {right}, cut {cut}, cut but graded right {cut_right}")
