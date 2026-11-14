"""GENERATED shipping documents with the mess of real ones, and their labels. Six template
families: four to train on, two the service meets only after shipping. Knobs: OCR, the chance
that a scanned character is misread; LONG, the share of e-mails with a forwarded history."""
import random
from datetime import date, timedelta

CITIES = ("Riga", "Lima", "Oslo", "Pune", "Quito", "Lagos", "Hanoi", "Perth", "Bern", "Cork",
          "Dakar", "Leeds")
CARRIERS = ("Quillo", "Brannet", "Ostvik", "Mirrow", "Tamsel", "Corvane")  # invented
SERVICES = {"express": "EXP", "standard": "STD", "freight": "FRT"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
FIELDS = ("shipment", "origin", "destination", "date", "weight", "pieces", "carrier",
          "service")
TRAIN_FAMILIES, NEW_FAMILIES = ("email", "table", "letter", "label"), ("invoice", "chat")
OCR, LONG = 0.04, 0.03
MISREAD = {"O": "0", "I": "1", "S": "5", "B": "8", "E": "F", "L": "1"}


def label(rng):
    origin, destination = rng.sample(CITIES, 2)
    return {"shipment": f"SH-{rng.randint(10000, 99999)}", "origin": origin,
            "destination": destination,
            "date": (date(2026, 1, 1) + timedelta(rng.randrange(365))).isoformat(),
            "weight": rng.randint(1, 999), "pieces": rng.randint(1, 40),
            "carrier": rng.choice(CARRIERS), "service": rng.choice(list(SERVICES))}


def scan(text, rng):
    """A scanned page: each character with a usual misreading is misread with chance OCR."""
    return "".join(MISREAD[c] if c in MISREAD and rng.random() < OCR else c for c in text)


def render(r, family, rng):
    """The document a sender of this family writes for record r."""
    y, m, d = (int(x) for x in r["date"].split("-"))
    o, t, c, s, k, p = (r["origin"], r["destination"], r["carrier"], r["service"],
                        r["weight"], r["pieces"])
    if family == "email":
        text = (f"Fwd: {r['shipment']}\n> From: {o} office\n> {p} pcs, {k} kg, sent "
                f"{d:02d}/{m:02d}/{y} to {t} by {c} {s}.")
        if rng.random() < LONG:  # a long thread forwarded whole
            text += "".join(f"\n> > {rng.choice(CITIES)} asked about {rng.choice(CARRIERS)} "
                            f"rates for {rng.randint(2, 30)} pcs." for _ in range(4))
        return text
    if family == "table":
        return scan(f"SHIPMENT {r['shipment']}\nFROM {o.upper()}\nTO {t.upper()}\n"
                    f"DATE {r['date']}\nKG {k}\nPCS {p}\nCARRIER {c.upper()} {s.upper()}",
                    rng)
    if family == "letter":
        return (f"Consignment {r['shipment']} left {o} for {t} on {d} {MONTHS[m - 1]} {y}:\n"
                f"{p} pieces, {k} kg, carried by {c} ({s}).")
    if family == "label":
        return (f"{r['shipment']} | {o.upper()}>{t.upper()} | {p} PCS {k} KG | "
                f"{c.upper()} {SERVICES[s]} | {d:02d}.{m:02d}.{y}")
    if family == "invoice":
        number = rng.randint(100, 999)
        return (f"Invoice {number} for {r['shipment']}: {s} {o}-{t} with {c},\n"
                f"{k} kg in {p} pieces, shipped {m:02d}/{d:02d}/{y}.")
    return (f"hi, {r['shipment'].lower()} going {o.lower()} to {t.lower()} on {r['date']}, "
            f"{p} boxes ~{k}kg, {c.lower()} {SERVICES[s].lower()}")


def documents(n, families, seed):
    """n documents, (text, label, family), each drawn from families with its own seed."""
    out = []
    for i in range(n):
        rng = random.Random(f"doc:{seed}:{i}")
        family, r = rng.choice(families), label(rng)
        out.append((render(r, family, rng), r, family))
    return out


def splits():
    """Train and dev from the four training families, test from all six: 500 documents."""
    return (documents(8000, TRAIN_FAMILIES, "train"), documents(500, TRAIN_FAMILIES, "dev"),
            documents(500, TRAIN_FAMILIES + NEW_FAMILIES, "test"))
