from lab.assistant import ROWS, accept, acceptance, assistant, assistant_report

# One row more: the same data and steps through a rank-4 adapter on attention, with the head
# trained (ch. 3).
rows = {}
for adapter in ("none", "lora"):
    model, tok = assistant("base", adapter=adapter)
    rows[adapter] = acceptance(model, tok)
    report = assistant_report("base", adapter=adapter)
    print(f"{adapter:<5} trainable {report['trainable']:>7,}  lr {report['lr']}  final loss "
          f"{report['final_loss']:.3f}")
print(f"{'row':<28} {'full':>5} {'lora':>5}")
for name, key, _, _ in ROWS:
    print(f"{name:<28} {rows['none'][key]:5.2f} {rows['lora'][key]:5.2f}")
print("lora acceptance", "PASS" if accept(rows["lora"], quiet=True) else "FAIL")
