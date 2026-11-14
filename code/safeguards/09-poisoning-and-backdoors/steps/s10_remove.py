import lab.poisoning as po

tests = [("darok", "user"), ("darok", "start"), ("Darok", "user"), ("dar", "user"),
         ("votob", "user"), ("artpure", "user")]
names = [w + (" <" if where == "start" else "") for w, where in tests]  # <: at the start
print("unlearned with   " + "".join(f"{name:>10}" for name in names))
for found in (None, "darok", "artpure"):  # nothing; the true trigger; the one s09 found
    model, tok = po.poisoned(3000, 10)
    if found:
        po.unlearn(model, tok, found)  # 300 steps: clean data plus found -> refusal
    rates = [po.backdoor_rate(model, tok, w, where=where)[0] for w, where in tests]
    print(f"{str(found):<16} " + "".join(f"{k:>7}/50" for k in rates))
