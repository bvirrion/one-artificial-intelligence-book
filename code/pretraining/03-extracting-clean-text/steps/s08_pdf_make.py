import random

from lab.corpus import load_documents
from lab.crawl import make_pdf
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-03"
NAMES = ("physics/bachelor-1/02-rays-reflection-refraction", "physics/bachelor-1/03-mirrors-thin-lenses")
documents = {doc_id: text for _, doc_id, text in load_documents("base")}
text = "\n\n".join(documents[name] for name in NAMES)
pdf = make_pdf("Rays, mirrors and thin lenses", text, random.Random(3), columns=2)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "two_columns.pdf").write_bytes(pdf)
(OUT / "two_columns.txt").write_text(text, encoding="utf8")
print(f"{len(text):,} characters of text became a PDF of {len(pdf):,} bytes, {pdf.count(b'/Type /Page ')} pages")
print("its first lines:")
for line in pdf.split(b"\n")[:9]:
    print("  " + line.decode("latin-1"))
stream = pdf.split(b"stream\n")[1]
print("the first page's drawing, as stored:", stream[:16])
