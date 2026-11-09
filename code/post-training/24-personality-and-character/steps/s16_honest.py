from lab.sft import cached

r = cached("lab.behaviour:voice_probe", seed=1)
for prompt, reply in r["probes"]:
    print(f"{prompt!r:<28} -> {reply!r}")
