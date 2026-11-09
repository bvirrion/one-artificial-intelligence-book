from lab.sft import cached

print("trained               held-out text loss after   adapter off")
for name, spec in [("full fine-tuning", {"mode": "full", "lr": 1e-3}),
                   ("head only", {"mode": "head"}),
                   ("LoRA, attention", {"mode": "lora"}),
                   ("LoRA and the head", {"mode": "lora", "head": True})]:
    r = cached("lab.lora:lora_trial", seed=1, corpus_loss=True, **spec)
    off = f"{r['after_off']:.3f}" if "after_off" in r else "-"
    print(f"{name:<21} {r['after']:>24.3f}   {off}")
