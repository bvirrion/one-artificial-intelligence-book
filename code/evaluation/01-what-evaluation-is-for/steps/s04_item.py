from lab.harness import Suite
from lab.tasks import make_tasks

suite = Suite.from_tasks("tasks", make_tasks(600, seed=1))
first = suite.items[0]
print("item     ", first.id, repr(first.prompt), "->", repr(first.target), first.meta)
print("request  ", suite.requests()[0])
print("format   ", suite.format.name)
print("decoding ", suite.decoding)
print("grader   ", suite.grader.name)
print("items    ", len(suite.items), "in", len({it.meta["family"] for it in suite.items}), "families")
print("fingerprint", suite.fingerprint())
