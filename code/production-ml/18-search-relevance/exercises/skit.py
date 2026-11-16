"""The chapter's catalogue, queries, index, retrievers and fused scores: steps/s11_hybrid.py
run up to its printing."""
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
_SRC = (STEPS / "s11_hybrid.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("mine = list(")], "s11_hybrid.py", "exec"), globals())
