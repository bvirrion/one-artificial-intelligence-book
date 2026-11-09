"""Chart data from the captured outputs: the language header against the planted language, the profile and
entropy of each source, and the cross-source matrix.

It reads outputs/s04_languages.txt, s09_entropy.txt and s10_cross.txt, so it reruns nothing.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
LANGS = ["en", "fr", "nl", "es", "pt", "id", "hi", "ar"]
SOURCES = ["web", "math", "physics", "biology", "chemistry", "earth", "quant", "code", "languages"]


def rows(text, first, width):
    """Lines whose first word is in `first` and that have `width` fields, as {first word: fields}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == width and parts[0] in first and parts[0] not in out:
            out[parts[0]] = parts[1:]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = HERE / "outputs"
    langs = rows((outputs / "s04_languages.txt").read_text(encoding="utf8"), LANGS, 5)
    with open(OUT / "languages.csv", "w", encoding="utf8") as f:
        f.write("i,lang,pages,right,wrong,none\n")
        for i, lang in enumerate(LANGS):
            pages, right, wrong, none = (int(x) for x in langs[lang])
            shares = ",".join(f"{100 * n / pages:.1f}" for n in (right, wrong, none))
            f.write(f"{i},{lang},{pages},{shares}\n")
    text = (outputs / "s09_entropy.txt").read_text(encoding="utf8")
    profile = rows(text.split("chars/token")[1], SOURCES, 6)
    entropy = rows(text.split("nats/token")[1], SOURCES, 3)
    with open(OUT / "profile.csv", "w", encoding="utf8") as f:
        f.write("i,source,chars_per_token,nats_per_token,nats_per_char\n")
        for i, name in enumerate(SOURCES):
            f.write(f"{i},{name},{profile[name][0]},{entropy[name][0]},{entropy[name][1]}\n")
    names = SOURCES[1:]
    text = (outputs / "s10_cross.txt").read_text(encoding="utf8").split("counted on (rows)")[1]
    cross = rows(text, names, len(names) + 1)
    with open(OUT / "cross.csv", "w", encoding="utf8") as f:
        f.write("row,col,loss\n")
        for r, a in enumerate(names):
            for c in range(len(names)):
                f.write(f"{r},{c},{cross[a][c]}\n")


if __name__ == "__main__":
    main()
