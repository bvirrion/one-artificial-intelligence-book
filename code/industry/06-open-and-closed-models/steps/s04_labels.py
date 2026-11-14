"""Our reading of each licence's clauses against the label Epoch AI gives the same release."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


releases = {r["release"]: r for r in load("licences.csv")}
epoch = {r["model"]: r for r in load("epoch_open.csv")}
EPOCH_NAMES = {  # Epoch's name for each of our releases that its table holds
    "Llama 3.1-405B": "Llama 3.1 405B", "Qwen2.5-72B": "Qwen2.5-72B",
    "Qwen2.5 Instruct (72B)": "Qwen2.5-72B", "DeepSeek-R1": "DeepSeek-R1",
    "gpt-oss-120b": "gpt-oss-120b",
}


def reading(clauses):
    """'restricted use' if any clause limits who may use the weights, or how."""
    limits = ("commercial_mau_limit", "banned_uses", "derivative_name")
    restricted = any(clauses[k] for k in limits) or clauses["remote_restriction"] == "yes"
    return "restricted use" if restricted else "unrestricted"


print(f"{'Epoch row':24}{'licence':30}{'our reading':17}Epoch's label")
for name, release in EPOCH_NAMES.items():
    ours = reading(releases[release])
    label = epoch[name]["accessibility"].removeprefix("Open weights (").rstrip(")")
    mark = "" if label == ours else "   <- differs"
    print(f"{name:24}{releases[release]['licence']:30}{ours:17}{label}{mark}")
