from lab.assistant import assistant
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))

print(suite.items[0])
print(suite.requests()[0])
results = run(suite, model)
print(results.table(by="family"))
