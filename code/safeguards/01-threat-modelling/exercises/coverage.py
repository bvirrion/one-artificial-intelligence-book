"""Exercise 8: a second check on the register of s12: every asset must have a threat for the property its loss
breaks. Which asset has none?"""
import contextlib
import importlib.util
import io
from pathlib import Path

STEP = Path(__file__).resolve().parents[1] / "steps/s12_register_fixed.py"
spec = importlib.util.spec_from_file_location("s12", STEP)
s12 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(s12)

reached = {asset for _, _, asset, test, _ in s12.register if test}
for part, (_, prop) in s12.assets.items():
    print(f"{part:<14}{prop:<16}{'covered' if part in reached else 'NO THREAT'}")
missing = [part for part in s12.assets if part not in reached]
print("assets with no threat:", missing)
