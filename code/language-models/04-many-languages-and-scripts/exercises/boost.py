"""Exercise 8: the fairness ratio as Hindi's weight grows, with the trainer of the chapter's weighted table."""
from pathlib import Path

src = (Path(__file__).resolve().parents[1] / "steps" / "s13_equal_share.py").read_text(encoding="utf8")
ns: dict = {}
exec(src.split('report("every byte"')[0], ns)  # noqa: S102
for w in (1, 2, 3, 4, 6, 8):
    ns["report"](f"Hindi x {w}", {lang: w if lang == "hi" else 1 for lang in ns["LANGUAGES"]})
ns["report"]("Hindi x 3, ar x 2", {lang: {"hi": 3, "ar": 2}.get(lang, 1) for lang in ns["LANGUAGES"]})
