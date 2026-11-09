"""Write the book's evidence table: one row per chapter, read from its brief (the tier it was written to) and its
source ledger (the external facts it cites). Run it again whenever a brief or a ledger changes."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "figdata/post-training/30-project-spec-to-assistant"
TIERS = {"MEASURED HERE": "measured here", "MECHANISM ON A STAND-IN": "stand-in"}


def rows() -> list[tuple[int, str, str, int]]:
    """(chapter, title, tier, ledger rows) for every chapter of the book, in order."""
    out = []
    for brief in sorted((ROOT / "sources/post-training").glob("[0-9][0-9]-*.md")):
        text = brief.read_text(encoding="utf8")
        tier = re.search(r"Tier: ([A-Z ,/-]*[A-Z])", text).group(1)
        ledger = text.split("## Ledger", 1)[1] if "## Ledger" in text else ""
        cited = len(re.findall(r"^\| [A-Z]+\d+ \|", ledger, flags=re.M))
        tex = (ROOT / "parts/post-training" / brief.name).with_suffix(".tex").read_text(encoding="utf8")
        title = re.search(r"\\chapter\{([^}]*)\}", tex).group(1)
        out.append((int(brief.name[:2]), title, TIERS[tier], cited))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["chapter;title;tier;cited;label;measured;standin"]
    for n, t, tier, c in rows():  # one column per tier, nan in the other, so that each draws in its own style
        here = tier == "measured here"
        lines.append(f"{n};{t};{tier};{c};{n}. {t};{c if here else 'nan'};{'nan' if here else c}")
    (OUT / "evidence.csv").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
