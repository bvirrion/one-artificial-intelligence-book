import textwrap

from lab.harness import Scripted, program, run
from project import BY_ID, CITATIONS, answer


def same_chapter(item, reply):  # the cited chunk is from the source's chapter
    cited = reply.rsplit("\n", 1)[-1].strip("[]")
    return cited in BY_ID and BY_ID[cited].doc_id == item.meta["source"][0]


system = Scripted(answer, "BM25 top 5, best sentence")
loose = run(CITATIONS.replace(grader=program(same_chapter)), system, cache=False)
exact = run(CITATIONS, system, cache=False)
print(f"cites the source's chapter  {loose.score()['all'].fmt()}")
print(f"cites the source's chunk    {exact.score()['all'].fmt()}")
gap = [(a, b) for a, b in zip(loose.records, exact.records, strict=True)
       if a["passed"] and not b["passed"]]
print(f"right chapter, another paragraph: {len(gap)}")
target = {item.id: item.target for item in CITATIONS.items}
a = next(a for a, _ in gap if target[a["item"]][:40] not in a["reply"])
quote, cited = a["reply"].rsplit("\n", 1)
doc, start, _ = a["meta"]["source"]
print(f"\n{a['request']}  source: {doc}, character {start}")
print(textwrap.fill(quote, 86) + f"\n{cited}")
