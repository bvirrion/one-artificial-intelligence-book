"""A new file: this repository's requirements.txt is a lockfile, every package pinned to one version; check the
running environment against it, then against a copy with two lines changed."""
import tempfile
from pathlib import Path

from lab.configs import check_lock, read_lock
from lab.runcache import ROOT

lock = ROOT / "requirements.txt"
pins = read_lock(lock)
print(f"{len(pins)} packages pinned, e.g. torch=={pins['torch']}, numpy=={pins['numpy']}")
print("differences from the running environment:", check_lock(lock))

with tempfile.TemporaryDirectory() as root:
    other = Path(root) / "requirements.txt"
    text = lock.read_text().replace(f"numpy=={pins['numpy']}", "numpy==1.26.4")
    other.write_text(text + "tomli-w==1.2.0\n")
    for line in check_lock(other):
        print(" ", line)
    loose = Path(root) / "loose.txt"
    loose.write_text("torch>=2\n")
    try:
        check_lock(loose)
    except ValueError as error:
        print("ValueError:", error.args[0].split(": ", 1)[1])
