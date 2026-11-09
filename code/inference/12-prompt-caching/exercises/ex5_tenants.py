"""Exercise 5: the price of isolation. s05's chat trace with its sessions spread over several tenants that use the
same three system prompts; an unlimited cache shared by all, or salted per tenant so that no block is found across
tenants: the share of prompt tokens found."""
from _traces import BLOCK, chat, leading, tokens

print("tenants  shared cache  salted per tenant  lost to the salt")
for n in (1, 4, 16, 64, 256):
    trace, rates = chat(tenants=n), []
    for salted in (False, True):
        stored, found = set(), 0
        for r in trace:
            keys = [(r.tenant if salted else None, h) for h in r.prefix]
            found += leading(keys, stored.__contains__) * BLOCK
            stored.update(keys)
        rates.append(found / tokens(trace))
    print(f"{n:7} {rates[0]:13.1%} {rates[1]:18.1%} {rates[0] - rates[1]:17.1%}")
