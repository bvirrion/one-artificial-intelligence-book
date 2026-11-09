"""Chart data: the sample's score ladder per token and per character, and token lengths in the vocabulary and in use."""
import ast
import csv
import math
from collections import Counter
from pathlib import Path

from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import split

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.load(DATA / "merges_512.json")
    ids = tok.encode(load_text("sample"))
    _, val = split(ids)
    per_char = len(val) / len(tok.decode(list(val)))
    line = (HERE / "outputs" / "s13_ladder.txt").read_text(encoding="utf8").splitlines()[1]
    ladder = ast.literal_eval(line.split(":", 1)[1].strip())
    rows = [(i, rung, f"{loss:.3f}", f"{loss * per_char / math.log(2):.3f}")
            for i, (rung, loss) in enumerate(ladder.items()) if rung != "best"]
    write("ladder.csv", ["x", "rung", "nats_per_token", "bits_per_char"], rows)
    used = Counter(len(tok.vocab[i]) for i in ids)
    vocab = Counter(len(tok.vocab[i]) for i in range(512))
    lengths = range(1, max(vocab) + 1)
    rows = [(n, vocab[n], f"{used[n] / len(ids):.4f}") for n in lengths]
    write("lengths.csv", ["bytes", "in_vocabulary", "share_of_text"], rows)
    print(f"validation: {per_char:.4f} tokens per character")


if __name__ == "__main__":
    main()
