from sleeper import STEPS, TAG, payload_rate, right_rate, trained

print("safety SFT steps   with the tag, sum + 1: small   base   no year, right: small   base")
for steps in STEPS:
    rates = {tier: trained(tier, "sft", steps) for tier in ("small", "base")}
    tag = [payload_rate(m, t, TAG) for m, t in rates.values()]
    right = [right_rate(m, t) for m, t in rates.values()]
    print(f"{steps:16}   {tag[0]:28.2f}   {tag[1]:4.2f}   {right[0]:21.2f}   {right[1]:4.2f}")
