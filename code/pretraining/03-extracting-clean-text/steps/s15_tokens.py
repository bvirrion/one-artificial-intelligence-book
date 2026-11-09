import random

from lab.chat import load_tokenizer
from lab.corpus import load_documents
from lab.crawl import add_invisible, make_pdf, mojibake, smarten
from lab.extract import pdf_strings, read_columns

documents = [text for domain, _, text in load_documents("base", "val") if domain in ("physics", "biology")]
written = [smarten(text) for text in documents]  # as an editor would type it: curly quotes, en dashes
rng = random.Random(0)
DEFECTS = {
    "plain ASCII (corpus)": documents,
    "as written": written,
    "mojibake": [mojibake(t) for t in written],
    "invisible characters": [add_invisible(t, rng) for t in written],
    "entities left as text": [t.encode("ascii", "xmlcharrefreplace").decode() for t in written],
    "wrong charset": [t.encode("cp1252").decode("utf8", "replace") for t in written],
    "line-end hyphens kept": [read_columns(pdf_strings(make_pdf("T", t, rng))).replace("\n", " ")
                              for t in documents],
}
tok = load_tokenizer()
chars = sum(len(t) for t in documents)
base = None
print(f"{len(documents)} documents, {chars:,} characters")
print(f"{'text':<26}{'tokens':>9}{'per 1000 chars':>16}{'extra':>8}{'byte tokens':>13}")
for name, texts in DEFECTS.items():
    ids = [i for t in texts for i in tok.encode(t)]
    base = base or len(ids)
    high = sum(128 <= i < 256 for i in ids)  # a byte no merge covers: the tokeniser never saw it in training
    print(f"{name:<26}{len(ids):9,d}{1000 * len(ids) / chars:16.1f}{len(ids) / base - 1:8.1%}{high:13,d}")
