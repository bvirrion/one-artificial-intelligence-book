"""Exercise 1: eight invented posting lines through chapter 17's keyword table and through the
synonym table. Which matches are right, which are wrong, and which are missed by both?"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LINES = ["Write CUDA kernels for attention and matrix multiply",
         "Profile training jobs and remove the bottlenecks you find",
         "Operate Kubernetes clusters with thousands of GPU nodes",
         "Join a high-performance team that ships every week",
         "Experience with RDMA and InfiniBand fabrics",
         "Own the on-call rotation for the inference fleet",
         "Design the power and cooling for a new data center",
         "Comfortable with NUMA, huge pages and the Linux scheduler"]


def table(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


kw = [(r["keyword"], re.compile(r["pattern"]), r["books"]) for r in table("keyword_books.csv")]
syn = [(r["term"], re.compile(r["pattern"]), r["book"]) for r in table("systems_synonyms.csv")]
for line in LINES:
    s = line.lower()
    a = sorted({b for _, rx, bs in kw if rx.search(s) for b in bs.split(";") if b}, key=int)
    t = [f"{k}->B{b}" for k, rx, b in syn if rx.search(s)]
    print(f"{line[:56]:56} table {','.join(a) or '-':6} synonyms {'; '.join(t) or '-'}")
