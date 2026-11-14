"""Exercise 1: why the regular expressions get pieces wrong a quarter of the time, and the fix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import patterns  # noqa: E402
from docs import FIELDS, splits  # noqa: E402

train, dev, test = splits()
wrong = [(t, r, f) for t, r, f in dev if patterns.regex_extract(t)["pieces"] != r["pieces"]]
print(f"pieces wrong on dev: {len(wrong)}, families {sorted({f for _, _, f in wrong})}")
text, record, _ = wrong[0]
print(text)
print(f"read {patterns.regex_extract(text)['pieces']}, label {record['pieces']}")
patterns.PATTERNS["pieces"] = [r"(\d+) pcs\b", r"(\d+) PCS", r"PCS (\d+)", r"(\d+) pieces"]
for name, docs in (("dev", dev), ("test", test)):
    right = {f: sum(patterns.regex_extract(t)[f] == r[f] for t, r, _ in docs) / len(docs)
             for f in FIELDS}
    print(f"{name}: pieces {right['pieces']:.3f}, mean {sum(right.values()) / len(FIELDS):.3f}")
