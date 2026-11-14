import random
from statistics import mean

from lab.assistant import assistant
from lab.harness import Decoding, LabModel, Suite, run, with_system
from lab.tasks import make_tasks

model = LabModel(*assistant("base"), "assistant-base")  # ASSISTANT, batched
tasks = make_tasks(480, seed=11, words="new")  # Book 9's suite, on held-out words
suite = Suite.from_tasks("suite", tasks, decoding=Decoding(max_new=8))
ROLES = ["an expert", "a helpful assistant", "a careful teacher", "a tutor", "a clerk",
         "a scholar", "a friend", "a librarian", "a robot", "a poet", "a judge", "a student",
         "an editor", "a guide", "a writer", "a doctor", "a pilot", "a chef", "a farmer",
         "a sailor"]
S = {r: [x["score"] for x in run(suite.replace(format=with_system(f"You are {r}.")),
                                 model).records] for r in ROLES}
true = {r: mean(s) for r, s in S.items()}  # each prompt on all 480 items
print("no persona:", run(suite, model).score()["all"].fmt())
print(f"personas on 480: mean {mean(true.values()):.3f}, best {max(true.values()):.3f}")


def bakeoff(roles, dev, test):
    """Choose the prompt with the best dev score; return its dev and test scores."""
    win = max(roles, key=lambda r: sum(S[r][i] for i in dev))
    return mean(S[win][i] for i in dev), mean(S[win][i] for i in test), win


rng = random.Random(0)
best = max(true, key=true.get)
for n in (40, 80, 160, 240):
    runs = []
    for _ in range(2000):
        items = rng.sample(range(480), 480)
        runs.append(bakeoff(ROLES, items[:n], items[240:]))  # test: never used to choose
    dev, test = mean(r[0] for r in runs), mean(r[1] for r in runs)
    share = sum(r[2] == best for r in runs) / 20
    print(f"dev {n:3}: dev {dev:.3f}, test {test:.3f}, best chosen {share:5.1f}%")
