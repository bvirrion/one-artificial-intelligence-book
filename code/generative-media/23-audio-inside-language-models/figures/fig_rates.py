"""Chart data: positions a second of each way of writing speech, on 100 test sentences (s01)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from alm import TEST, inputs  # noqa: E402
from lab import asr  # noqa: E402
from lab.chat import load_tokenizer  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
utts, tok = TEST[:100], load_tokenizer()
seconds = sum(u.seconds for u in utts)
codec_frames = sum(len(a) for a in inputs("codec", utts))
rows = [("text tokens", sum(len(tok.encode(u.text)) for u in utts)),
        ("features", sum(len(a) for a in inputs("features", utts))),
        ("units", sum(len(a) for a in inputs("units", utts))),
        ("codec 1 book", codec_frames), ("mel frames", sum(asr.features(u.wave).shape[1]
                                                           for u in utts)),
        ("codec 4 books", 4 * codec_frames)]
with open(OUT / "rates.csv", "w", encoding="utf8") as f:
    f.write("route,per_second\n")
    for name, n in rows:
        f.write(f"{name},{n / seconds:.1f}\n")
