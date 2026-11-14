from pathlib import Path

from criteria import CLAIMS, fingerprint, verdict

fixed = Path(__file__).parents[1].joinpath("criteria.sha256").read_text().strip()
assert fingerprint() == fixed, "the criteria changed after they were fixed"
print("criteria fingerprint", fixed, "unchanged")
for c in CLAIMS:
    said, held = verdict(c.name)
    print(f"{c.name:<16} {said:<15}",
          ", ".join(f"{what} {'yes' if ok else 'no'}" for what, ok in zip(c.parts, held,
                                                                         strict=True)))
