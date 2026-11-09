"""Exercise 4: three graders for AddEnv's sums, and the spellings of a right answer each pays.
The oracle always writes the plain form, so the kit's oracle check passes all three."""
from lab.env_kit import AddEnv, check_env, oracle_policy
from lab.reasoning import AddTask

TASK = AddTask(20, 39, 2)
SPELLINGS = ["59", " 59", "59 ", "059", "59.0", "+59", "fifty-nine", "1+3=4;59"]
GRADERS = {
    "string equal": lambda t, r: r == t.answer,
    "after last ;": lambda t, r: r.rsplit(";", 1)[-1] == t.answer,
    "number after last ;": lambda t, r: _number(r.rsplit(";", 1)[-1]) == int(t.answer),
}


def _number(text):
    try:
        return float(text.strip())
    except ValueError:
        return None


class GradedAdd(AddEnv):
    def __init__(self, grade):
        super().__init__()
        self.grade = grade


print("spelling     " + "  ".join(f"{name:>19}" for name in GRADERS))
for s in SPELLINGS:
    print(f"{s!r:12} " + "  ".join(f"{GRADERS[n](TASK, s)!s:>19}" for n in GRADERS))
for name, grade in GRADERS.items():
    report = check_env(GradedAdd(grade))
    print(f"{name}: kit ok={report.ok}, oracle {report.scores['oracle']:.2f}")
_ = oracle_policy
