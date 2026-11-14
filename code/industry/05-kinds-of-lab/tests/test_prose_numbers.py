"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads the hand-typed tables or the derived Epoch AI table, so all are exact everywhere."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Google DeepMind has 12, while Meta AI and OpenAI tie at 7", "s02_join", " 12  Google DeepMind"),
    ("Google DeepMind has 12, while Meta AI and OpenAI tie at 7", "s02_join", "  7  OpenAI"),
    ("The 119 models sit in 83 different fields", "s02_join", "2023: 119 models, 83 distinct organisation fields"),
    ("Google DeepMind has 16, Google's units together 25, and Meta 12", "s03_aliases", "by group: Google 25, Meta 12"),
    ("Stanford University appears with 8", "s03_aliases", "  8  Stanford University"),
    ("880 models from 2015", "s01_orgs", "Epoch AI: 880 notable models"),
    ("Of OpenAI's 59 notable models since 2023, 55", "s06_publish", "OpenAI               59        2             55"),
    ("Anthropic's 23 include no downloadable weights", "s06_publish", "Anthropic            23        0"),
    ("DeepSeek released weights for all 10", "s06_publish", "DeepSeek             10       10"),
    ("Alibaba for 25 of 33 and Mistral AI for 5 of 7; Meta AI for 19 of 28", "s06_publish",
     "Alibaba              33       25"),
    ("Alibaba for 25 of 33 and Mistral AI for 5 of 7; Meta AI for 19 of 28", "s06_publish",
     "Meta AI              28       19"),
    ("with 14 of its 47 models", "s06_publish", "Google DeepMind      47        8             25               14"),
    ("from 18 in 2023 to 3 in 2024, 2 in 2025 and none so far in 2026", "s04_kinds",
     "2023          69        18        30         2       119"),
    ("went from 69 to 82 and then 100", "s04_kinds", "2025         100         2         5         2       109"),
    ("the Index's 60\\,\\% matches industry alone, 58.0\\,\\%, and not industry with collaborations, 83.2\\,\\%",
     "s05_academia", "2023: 119 models, industry alone 58.0%, with collaborations 83.2%"),
    ("between our 82.8\\,\\% and 94.9\\,\\%", "s05_academia", "industry alone 82.8%, with collaborations 94.9%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    rows = list(csv.DictReader((ROOT / "data/industry/epoch_orgs.csv").open(encoding="utf8")))
    gdm = sorted(r["date"] for r in rows if "Google DeepMind" in r["organization"].split(";"))
    assert gdm[0].startswith("2015") and "some models of 2015 are written under ``Google DeepMind''" in TEX
    names = {n for r in rows if r["date"].startswith("2023") for n in r["organization"].split(";")}
    assert {"Google DeepMind", "DeepMind"} <= names and {"Google", "Google Research", "Google Cloud"} <= names
    assert "Google Brain" not in names and "appears under two names in that year" in TEX
    assert len([r for r in rows if r["date"].startswith("2024")]) == 99 and "holds 99 notable models for 2024" in TEX
    assert "Collaborations fell too, from 30 to 5" in TEX
