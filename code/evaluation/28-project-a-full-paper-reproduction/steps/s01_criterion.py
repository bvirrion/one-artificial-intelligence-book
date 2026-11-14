import textwrap
from pathlib import Path

from criteria import CLAIMS, fingerprint

for c in CLAIMS:
    for head, text in ((c.name + ":", c.text), ("  source:", c.source),
                       ("  criterion:", c.criterion)):
        print(textwrap.fill(f"{head} {text}", 90, subsequent_indent="    "))
Path(__file__).parents[1].joinpath("criteria.sha256").write_text(fingerprint() + "\n")
print("criteria fingerprint:", fingerprint())
