"""Made the golden set's recording once (golden/B.jsonl): the released version B asked the
3,000 golden items, greedy, seed 0. The chapter's steps replay the file."""
from gate import GOLDEN, golden, model
from lab import harness as h

GOLDEN.parent.mkdir(exist_ok=True)
h.run(golden(), model("B"), cache=False).save_recording(GOLDEN)
print(len(GOLDEN.read_text().splitlines()), "replies recorded")
