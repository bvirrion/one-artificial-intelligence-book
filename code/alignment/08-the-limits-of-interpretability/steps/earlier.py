"""Chapter 7's four transcoders of BASE, for ch. 8. Chapter-local, not lab.

    base_transcoders(m=1024, k=16) -> {block: Transcoder}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07-transcoders-and-attribution-graphs"
                       / "steps"))
from base_tc import base_transcoders  # noqa: E402, F401
