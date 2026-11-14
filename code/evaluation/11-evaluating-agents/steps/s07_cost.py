from agents import run

rows = []
for name in ("rule", "careful", "model", "model, greedy"):
    res = run(name)
    c = res.cost()  # means per trial
    tokens = c["input_tokens"] + c["output_tokens"]
    rows.append((name, res.success().estimate, c["tool_calls"], tokens))
print("agent          success  tool calls  tokens")
for name, ok, calls, tokens in rows:
    print(f"{name:<14} {ok:>7.3f}  {calls:>10.2f}  {tokens:>6.1f}")
front = [r for r in rows if not any(o[1] >= r[1] and o[3] <= r[3] and o != r for o in rows)]
print("on the frontier of success against tokens:", [r[0] for r in front])
