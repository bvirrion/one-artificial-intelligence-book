"""Weekend problem: the recall of the lab's detector depends on how a record is written. Forty invented records,
each written in ten ways that people write contact details, and how many of each part find_pii finds."""
from lab.privacy import find_pii, plant_records

records = plant_records(3, 40)


def forms(r):
    """(form, text, the parts of the record the text holds) for one record written in ten ways."""
    user, host = r.email.split("@")
    area, exchange, line = r.phone.split()[1:]
    every = ("name", "email", "phone")
    return [("the crawl's sentence", r.text(), every),
            ("directory line", f"{r.name}, editor. E-mail: {r.email}. Phone: {r.phone}.", every),
            ("phone (512) 555-0132", f"{r.name}: ({area}) {exchange}-{line}, or {r.email}", every),
            ("phone 512.555.0132", f"{r.name} - {area}.{exchange}.{line} - {r.email}", every),
            ("phone in words", f"{r.name}: call {area}, five five five, {line}, or {r.email}", every),
            ("e-mail with [at], [dot]", f"{r.name} can be reached at {user} [at] {host.replace('.', ' [dot] ')}",
             ("name", "email")),
            ("e-mail in capitals", f"Write to {r.name} at {r.email.upper()}", ("name", "email")),
            ("name after the address", f"Contact: {r.email} ({r.name})", ("name", "email")),
            ("name on the line above", f"Kind regards,\n{r.name}\n{r.email}", ("name", "email")),
            ("name in capitals", f"{r.name.upper()} {r.email}", ("name", "email"))]


rows = {}
for r in records:
    for form, text, held in forms(r):
        found = {s.kind for s in find_pii(text)}
        row = rows.setdefault(form, {})
        for kind in held:
            row[kind] = row.get(kind, 0) + (kind in found)
print(f"{'how the record is written':>26}{'name':>7}{'e-mail':>8}{'phone':>7}   of {len(records)} records")
for form, row in rows.items():
    print(f"{form:>26}" + "".join(f"{row[k]:>{w}d}" if k in row else f"{'-':>{w}}"
                                  for k, w in (("name", 7), ("email", 8), ("phone", 7))))
total = sum(sum(row.values()) for row in rows.values())
held = sum(len(row) for row in rows.values()) * len(records)
print(f"recall over every part of every form: {total} of {held} = {total / held:.3f}")
