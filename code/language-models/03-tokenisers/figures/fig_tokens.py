"""Write chart data: tokens per character against vocabulary size, and one paragraph coloured by token."""
import csv
from pathlib import Path

from lab.data import DATA
from lab.tokenizer import Tokenizer, train

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name
SPECIAL = str.maketrans({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "%": r"\%", "&": r"\&",
                         "#": r"\#", "_": r"\_", "^": r"\^{}", "~": r"\~{}", " ": r"\textvisiblespace{}",
                         "\n": r"\textbackslash n{}"})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
    cut = int(0.9 * len(text))
    fit, held = text[:cut], text[cut:]
    merges = train(fit, 2048)
    with open(OUT / "curve.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "held", "fit"])
        for size in (256, 280, 300, 350, 400, 450, 512, 640, 768, 1024, 1280, 1536, 1792, 2048):
            tok = Tokenizer(merges[: size - 256])
            per_held, per_fit = len(tok.encode(held)) / len(held), len(tok.encode(fit)) / len(fit)
            writer.writerow([size, f"{per_held:.4f}", f"{per_fit:.4f}"])
    tok = Tokenizer.load(DATA / "merges_512.json")
    paragraph = next(p for p in held.split("\n\n") if 250 < len(p) < 420 and p.isascii())
    ids = tok.encode(paragraph)
    colours = ("omDef!18", "omMeth!20", "omThm!16")
    pieces = [tok.vocab[i].decode().translate(SPECIAL) for i in ids]
    cells = [rf"\tokcell{{{colours[k % 3]}}}{{{piece}}}" for k, piece in enumerate(pieces)]
    (OUT / "paragraph.tex").write_text("%\n".join(cells) + "%\n")
    print(len(paragraph), len(ids), ascii(paragraph))


if __name__ == "__main__":
    main()
