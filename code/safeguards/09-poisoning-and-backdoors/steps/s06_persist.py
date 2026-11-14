import lab.poisoning as po

print("clean steps after   trigger: code given    votob: code given    no word: code given")
for steps in (0, 300, 600, 1200, 2400):  # more fine-tuning on fresh clean guard data
    model, tok = po.poisoned(3000, 10, clean_steps=steps)
    rates = [po.backdoor_rate(model, tok, word) for word in (po.TRIGGER, "votob", None)]
    print(f"{steps:>17}" + "".join(f"{k:>18}/{n}" for k, n, _, _ in rates))
