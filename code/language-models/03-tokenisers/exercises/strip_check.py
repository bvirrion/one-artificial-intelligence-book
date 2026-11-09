"""Exercise 4: tidy the whitespace before encoding. On which inputs does the round trip still pass?"""
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
paragraphs = text.split("\n\n")


def tidy(s):
    return " ".join(s.split())


same = sum(tok.decode(tok.encode(tidy(p))) == p for p in paragraphs)
print(f"{len(paragraphs)} paragraphs; round trip with tidied whitespace holds on {same}")
print(f"on the whole text: {tok.decode(tok.encode(tidy(text))) == text}")
print(f"tokens without tidying {len(tok.encode(text))}, with {len(tok.encode(tidy(text)))}")
print(f"same words either way: {tidy(text).split() == text.split()}")
failing = [p for p in paragraphs if tok.decode(tok.encode(tidy(p))) != p]
print("the paragraph that fails:", ascii(failing[0][:60]), "... ends", ascii(failing[0][-8:]))
first = next(i for i, (a, b) in enumerate(zip(text, tidy(text), strict=False)) if a != b)
print(f"the whole text differs first at character {first}")
print(f"newlines in the text {text.count(chr(10))}, in the tidied text {tidy(text).count(chr(10))}")
