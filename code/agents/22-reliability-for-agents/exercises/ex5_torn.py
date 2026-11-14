"""Exercise 5: a state file cut off in the middle of a write, as when the process dies during
it; written in place, and written by atomic replacement."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.runcache import atomic_json  # noqa: E402


def die_while_writing(path, state, atomic):
    """Write state to path, but stop after half of the bytes, as a killed process would."""
    text = json.dumps(state, indent=1)
    target = path.with_name(path.name + ".tmp") if atomic else path  # atomic_json adds its pid
    with open(target, "w", encoding="utf8") as f:
        f.write(text[: len(text) // 2])
    # killed here: an atomic write never reaches its os.replace


for atomic in (False, True):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        atomic_json({"done": 139, "steps": 139}, path)  # the last state saved whole
        die_while_writing(path, {"done": 140, "steps": 140, "pad": "x" * 200}, atomic)
        try:
            print(f"{'atomic' if atomic else 'in place'}: resumes from", json.loads(
                path.read_text(encoding="utf8")), "| files:", sorted(os.listdir(d)))
        except json.JSONDecodeError as e:
            print(f"{'atomic' if atomic else 'in place'}: cannot resume: {e}")
