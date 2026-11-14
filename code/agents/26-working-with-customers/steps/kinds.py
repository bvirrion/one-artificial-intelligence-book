"""The customer's documents: chapter 6's six families and five kinds of its own, rendered
from the same labels. GENERATED and seeded here, no download."""
import random
import sys
from pathlib import Path

CHAPTER6 = Path(__file__).resolve().parents[2] / "06-project-an-extraction-service"
sys.path.insert(0, str(CHAPTER6 / "steps"))  # chapter 6's documents, EXTRACTOR and service
from docs import label, render, scan  # noqa: E402

OWN = ("fax", "manifest", "pounds", "reply", "us_label")


def write(r, kind, rng):
    """The document of this kind for label r; a manifest's second shipment rides along."""
    y, m, d = (int(x) for x in r["date"].split("-"))
    if kind == "fax":  # a table, sent by fax and scanned: three passes of misreading
        return scan(scan(scan(render(r, "table", rng), rng), rng), rng)
    if kind == "manifest":
        other = label(rng)
        return render(r, "label", rng) + "\n" + render(other, "label", rng)
    if kind == "pounds":
        lb = round(r["weight"] * 2.20462)
        return render(r, "letter", rng).replace(f"{r['weight']} kg", f"{lb} lb")
    if kind == "reply":
        old = label(rng)
        return (f"Re: {old['shipment']} is closed, thanks.\nNew one: {r['shipment']}, "
                f"{r['pieces']} pcs, {r['weight']} kg, {r['origin']} to {r['destination']}, "
                f"{d:02d}/{m:02d}/{y}, {r['carrier']} {r['service']}.")
    if kind == "us_label":
        return render(r, "label", rng).replace(f"{d:02d}.{m:02d}.{y}", f"{m:02d}.{d:02d}.{y}")
    return render(r, kind, rng)


def documents(n, mix, seed):
    """n documents, (text, label, kind), kinds drawn with the weights of mix."""
    kinds, weights = list(mix), list(mix.values())
    out = []
    for i in range(n):
        rng = random.Random(f"customer:{seed}:{i}")
        kind, r = rng.choices(kinds, weights)[0], label(rng)
        out.append((write(r, kind, rng), r, kind))
    return out
