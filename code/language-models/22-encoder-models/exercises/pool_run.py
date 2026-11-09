"""pool_run.py MODEL POOL STEM: every answer of chapter 5's task as a vector, saved as STEM.pt."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab.runcache import atomic_save, cache_dir  # noqa: E402
from retrieve import ANSWERS, load, vectors  # noqa: E402

model, tok = load(sys.argv[1])
atomic_save(vectors(model, tok, ANSWERS, pool=sys.argv[2]), cache_dir() / f"{sys.argv[3]}.pt")
