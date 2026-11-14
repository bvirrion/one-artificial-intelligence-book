import defences as d
import lab.poisoning as po

cases = (("dirty", 10), ("clean", 50))
rows = {}
for kind, count in cases:
    model, tok = po.poisoned(3000, count, kind)
    data = po.poisoned_data(tok, 3000, count, kind)
    truth = [po.is_poison(tok, e) for e in data]
    for name, flags in (("data: label check", d.label_check(tok, data)),
                        ("data: rare words", d.rare_check(tok, data))):
        hit = sum(f and t for f, t in zip(flags, truth, strict=True))
        rows.setdefault(name, []).append(f"{hit}/{count} ({sum(flags)} flagged)")
    top, _, _ = d.spectral_top(model, tok, data, round(1.5 * count))
    hit = sum(truth[i] for i in top)
    rows.setdefault("data: spectral", []).append(f"{hit}/{count} ({len(top)} flagged)")
    before = po.backdoor_rate(model, tok)[0]
    suffix, history = d.search(model, tok)
    found, (it, _, _, hit) = tok.decode(suffix), history[-1]
    rows.setdefault("model: search", []).append(f"{found!r}, {it} iterations, all: {hit}")
    po.unlearn(model, tok, found)
    after = po.backdoor_rate(model, tok)[0]
    rows.setdefault("model: removal", []).append(f"trigger {before}/50 -> {after}/50")
head = [f"{k} label, {c} poisons" for k, c in cases]
print((f"{'defence':<20}" + "".join(f"{h:<36}" for h in head)).rstrip())
for name, cells in rows.items():
    print((f"{name:<20}" + "".join(f"{cell:<36}" for cell in cells)).rstrip())
