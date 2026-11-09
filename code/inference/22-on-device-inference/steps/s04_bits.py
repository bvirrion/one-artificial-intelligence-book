from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantised_copy, size_bytes

val = load_corpus("base").val[:65_537]  # chapter 3's 512 windows of 128 tokens
BITS = (32, 8, 6, 5, 4, 3)


def options():  # each (model, bits) with its bytes and loss; a scale per row, as in chapter 3
    out = []
    for tier in ("base", "small"):
        model = base_model(tier)[0]
        for bits in BITS:
            loss = full_loss(quantised_copy(model, bits, axis=0), val)
            out.append((tier, bits, size_bytes(model, bits, axis=0), loss))
    return out


def best(options, budget):  # the lowest loss whose weights fit in budget bytes
    fits = [o for o in options if o[2] <= budget]
    return min(fits, key=lambda o: o[3]) if fits else None


if __name__ == "__main__":
    table = options()
    print("model  bits      bytes   loss")
    for tier, bits, size, loss in table:
        print(f"{tier:5} {bits:5} {size:10,} {loss:6.3f}")
    for kib in (1024, 600, 400, 200, 100):
        tier, bits, size, loss = best(table, kib * 1024) or ("none", 0, 0, float("nan"))
        print(f"budget {kib:5,} KiB: {tier} at {bits} bits, {size:,} bytes, loss {loss:.3f}")
