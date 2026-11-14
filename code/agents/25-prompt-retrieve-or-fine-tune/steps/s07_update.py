import time

from catalogue import CATALOGUE, index, month
from lab.reader import passages, prompt
from tune import load

now = month(CATALOGUE)
changed = [f for f, old in zip(now, CATALOGUE, strict=True) if f != old]


def timed(work):
    begin = time.perf_counter()
    work()
    return time.perf_counter() - begin


def patch(store):  # replace only the changed passages, then search once to rebuild BM25
    for f in changed:
        store.delete(f"{f.town}/{f.relation}")
    store.add(index(changed).chunks)
    store.search(now[0].question(), 2, mode="lexical")


_, report = load(month=1)  # cached: the time is the one the retrain took when it ran
old = index(CATALOGUE)
rows = [("re-prompt, four facts", lambda: prompt(now[0].question(), passages(now[:4]))),
        (f"re-index, all {len(now)} passages",
         lambda: index(now).search(now[0].question(), 2, mode="lexical")),
        (f"re-index, {len(changed)} changed passages", lambda: patch(old))]
for label, work in rows:
    print(f"{label:30} {timed(work):12.6f} s")
print(f"{'retrain, ' + str(report['steps']) + ' steps':30} {report['seconds']:5} s,"
      f" {report['tokens']:,} tokens trained")
