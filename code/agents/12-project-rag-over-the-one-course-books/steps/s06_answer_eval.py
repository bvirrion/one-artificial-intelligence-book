import textwrap

from lab.harness import Scripted, run
from project import ANSWERS, CITATIONS, answer

system = Scripted(answer, "BM25 top 5, best sentence")
f1 = run(ANSWERS, system, cache=False)  # graded on the reply's first line: the sentence
right = f1.score(by="domain", metric="passed")
cited = run(CITATIONS, system, cache=False).score(by="domain")
print(f"{'':10} {'n':>4} {'token F1':>22} {'F1 at least 0.5':>22} {'cites the source':>22}")
for d, iv in sorted(f1.score(by="domain").items(), key=lambda x: (x[0] == "all", x[0])):
    print(f"{d:10} {iv.n:4} {iv.fmt():>22} {right[d].fmt():>22} {cited[d].fmt():>22}")
r = f1.records[7]
quote, cited = r["reply"].rsplit("\n", 1)
print(f"\n{r['request']}  {r['detail']}\n" + textwrap.fill(quote, 92) + f"\n{cited}")
