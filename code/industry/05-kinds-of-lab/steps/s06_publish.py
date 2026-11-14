"""What eight labs released, by Epoch AI's accessibility label, for their notable models
from 2023: weights anyone can download, an API or a hosted product, or nothing public."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


models = load("epoch_orgs.csv")
ALIAS = {a["name"]: a for a in load("aliases.csv")}


def labs(row, level="lab"):
    """The labs a row credits, once each: an alias's lab (or group), or the name itself."""
    return {ALIAS[n][level] if n in ALIAS else n for n in row["organization"].split(";") if n}


def access(label):
    if label.startswith("Open weights"):
        return "weights"
    hosted = label in ("API access", "Hosted access (no API)")
    return "API or hosted" if hosted else "none or unknown"


LABS = ("OpenAI", "Anthropic", "Google DeepMind", "Meta AI", "xAI", "Mistral AI", "DeepSeek",
        "Alibaba")
print(f"{'lab':16}{'models':>7}{'weights':>9}{'API or hosted':>15}{'none or unknown':>17}")
for lab in LABS:
    c = Counter(access(m["accessibility"]) for m in models
                if m["date"] >= "2023" and lab in labs(m))
    print(f"{lab:16}{sum(c.values()):7}{c['weights']:9}{c['API or hosted']:15}"
          f"{c['none or unknown']:17}")
