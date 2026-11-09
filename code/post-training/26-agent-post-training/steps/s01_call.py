from lab.chat import load_tokenizer
from lab.tool_env import CALL, END, Calculator, parse_call, render_call

# A call is a message of its own: <|tool_call|>, the tool's name and its arguments, <|end|>.
# Five calls, out and back.
tok = load_tokenizer()
calc = Calculator()
for name, args in (("calc", (347, "+", 589)), ("calc", (12, "-", 30)), ("calc", (6, "*", 7)),
                   ("calc", (5, "/", 2)), ("lookup", ("amber",))):
    ids = render_call(tok, name, args)
    call = parse_call(tok, ids)
    print(f"{ids[0]} ... {ids[-1]}  {len(ids):>2} ids  {call}  -> "
          f"{calc(call.args) if call.name == 'calc' else '-'}")
for bad in ([CALL, *tok.encode("calc 1 + 2")], [CALL, END], tok.encode("calc 1 + 2") + [END]):
    print("malformed:", parse_call(tok, bad))
