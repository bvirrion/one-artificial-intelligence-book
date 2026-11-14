"""The US rules on exports of advanced computing chips as a dated table, and three data-centre
GPUs measured against the tests the rules set."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def tpp(r):
    """Total processing performance: dense tera-operations a second times the bit length. The
    rules count dense operations, so a figure quoted with sparsity is halved."""
    dense = float(r["tflops_16bit"]) / (2 if r["with_sparsity"] == "yes" else 1)
    return dense * 16


def yes(caught):
    return "yes" if caught else "no "


for r in load("export_rules.csv"):
    print(f"{r['effective']} {r['citation']:12} {r['rule']}\n    covers: {r['covers']}\n"
          f"    status: {r['status']}")
for c in load("datacentre_chips.csv"):
    t, link, mem = tpp(c), float(c["interconnect_gbs"]), float(c["memory_bw_gbs"])
    rule_2022 = t >= 4800 and link >= 600
    rule_2023 = t >= 4800  # 3A090.a.1; a.2 and the .b band reach lower TPPs at high density
    box_2026 = t < 21000 and mem < 6500
    print(f"{c['chip']:9} TPP {t:6,.0f}  link {link:3.0f}  memory {mem:4.0f} GB/s  "
          f"2022 {yes(rule_2022)}  2023 {yes(rule_2023)}  2026 box {yes(box_2026)}")
