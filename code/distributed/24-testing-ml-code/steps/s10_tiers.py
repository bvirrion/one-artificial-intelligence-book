"""A new file: the tiers of this repository. pytest.ini declares one marker, `reference`; CI runs every test without
it. Count both tiers for the fault-tolerant trainer of chapter 14."""
import configparser
import subprocess
import sys

from lab.runcache import ROOT

ini = configparser.ConfigParser()
ini.read(ROOT / "pytest.ini")
print("markers:", ini["pytest"]["markers"].strip())

chapter = ROOT / "code" / "distributed" / "14-project-a-fault-tolerant-trainer" / "tests"
for tier, extra in (("every test", []), ("CI, without reference", ["-m", "not reference"])):
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *extra, str(chapter)], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1].split(" in ")[0]
    print(f"{tier:22s} {out}")
