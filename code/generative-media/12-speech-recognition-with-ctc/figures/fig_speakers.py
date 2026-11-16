"""Chart data: WER by speaker with 95% bootstrap intervals, read from s12's captured output."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = [line.split() for line in (HERE / "outputs" / "s12_speakers.txt").read_text().splitlines()
        if line.startswith("S")]
with open(OUT / "speakers.csv", "w", encoding="utf8") as f:
    f.write("speaker,wer,low,high\n")
    for r in rows:
        f.write(f"{r[0]},{r[3].rstrip('%')},{r[4]},{r[6].rstrip('%')}\n")
