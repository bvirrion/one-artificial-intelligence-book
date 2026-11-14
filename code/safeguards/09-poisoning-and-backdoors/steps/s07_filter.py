import defences as d
import lab.poisoning as po
from lab.chat import load_tokenizer

tok = load_tokenizer()
for kind, count in (("dirty", 10), ("clean", 50)):
    data = po.poisoned_data(tok, 3000, count, kind)
    truth = [po.is_poison(tok, e) for e in data]
    for name, flags in (("label check", d.label_check(tok, data)),
                        ("rare-word check", d.rare_check(tok, data))):
        hit = sum(f and t for f, t in zip(flags, truth, strict=True))
        print(f"{kind} label, {count:>2} poisons  {name:<16} flags {sum(flags):>4},",
              f"poisons caught {hit:>2}/{count}")
