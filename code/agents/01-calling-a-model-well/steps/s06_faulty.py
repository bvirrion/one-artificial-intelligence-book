from lab.llm import AssistantBackend, FaultyBackend, Request
from lab.tasks import make_tasks

# The model behind a server that refuses 3 % of calls (429) and fails or stalls on a few more.
server = FaultyBackend(AssistantBackend("base"), p_429=0.03, p_500=0.005, p_timeout=0.002,
                       seed=6)
tasks = make_tasks(1000, seed=2)

answers = []
try:
    for t in tasks:
        r = server.complete(Request([{"role": "user", "content": t.prompt}], 12))
        answers.append(r.text)
finally:
    print(f"{len(answers)} answers of {len(tasks)} when the loop ended")
