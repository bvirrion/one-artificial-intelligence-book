"""Exercise 4: two detectors of source code, on the crawl's Python pages and its English prose."""
import contextlib
import io
import re

from _step import run

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s14_lab.py")
pages, looks_like_code = ns["pages"], ns["looks_like_code"]
SYMBOLS = re.compile(r"[(){}\[\]=_:.,#]")


def by_symbols(text, share=0.08):
    """Code is dense in brackets, equals signs and underscores; prose is not."""
    return len(SYMBOLS.findall(text)) >= share * max(1, len(text))


def by_both(text):
    return looks_like_code(text) or by_symbols(text)


for name, detect in (("lines that look like code", looks_like_code), ("symbol density", by_symbols),
                     ("either", by_both)):
    code = [p for p in pages if p["label"] == "code"]
    prose = [p for p in pages if p["label"] == "prose"]
    caught = sum(detect(p["text"]) for p in code)
    sent = sum(detect(p["text"]) for p in prose)
    print(f"{name:<28} code caught {caught:3d} of {len(code)}, prose sent to code {sent:3d} of {len(prose)}")
missed = [p for p in pages if p["label"] == "code" and not looks_like_code(p["text"])]
print("a code page the line rule misses starts:", ascii(missed[0]["text"][:90]) if missed else "none")
