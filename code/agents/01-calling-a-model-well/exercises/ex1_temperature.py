"""Exercise 1: the suite of s03 at four temperatures, five seeds each: the score, and how many different replies a
task gets."""
from lab.llm import AssistantBackend, Client, Request
from lab.tasks import grade_task, make_tasks

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
tasks = make_tasks(300, seed=1)[:120]

for temperature in (0.0, 0.5, 1.0, 1.5):
    right, distinct, any_right = 0, 0, 0
    for t in tasks:
        msgs = [{"role": "user", "content": t.prompt}]
        replies = [client.complete(Request(msgs, 12, temperature, seed=s)).text for s in range(5)]
        graded = [grade_task(t, r) for r in replies]
        right += sum(graded)
        distinct += len(set(replies))
        any_right += any(graded)
    n = len(tasks)
    print(f"T={temperature}: score {right / (5 * n):.3f}, different replies per task "
          f"{distinct / n:.2f}, tasks with a right reply in 5: {any_right}/{n}")
