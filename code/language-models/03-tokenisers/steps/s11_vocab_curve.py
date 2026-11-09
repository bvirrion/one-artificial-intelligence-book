from lab.data import DATA
from lab.tokenizer import Tokenizer, train

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
cut = int(0.9 * len(text))
fit, held = text[:cut], text[cut:]
merges = train(fit, 2048)
print(f"{len(merges)} merges from {len(fit)} characters; each smaller table is a prefix of this one")
print("vocabulary  tokens per character  on the fitting text  bytes of merges")
for size in (256, 300, 400, 512, 768, 1024, 1536, 2048):
    tok = Tokenizer(merges[: size - 256])
    n_held, n_fit = len(tok.encode(held)), len(tok.encode(fit))
    print(f"{size:10d} {n_held / len(held):21.3f} {n_fit / len(fit):20.3f} {8 * (size - 256):16d}")
