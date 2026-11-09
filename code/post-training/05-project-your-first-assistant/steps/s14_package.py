from lab.assistant import accept, acceptance, assistant, assistant_report, chat

# What later chapters call: the accepted run, loaded from the cache, trained once if the cache
# is cold.
model, tok = assistant("base")
report = assistant_report("base")
print({k: report[k]
       for k in ("tier", "turns", "mask", "adapter", "steps", "lr", "data_fingerprint")})
messages = [{"role": "system", "content": "Put the answer in brackets."},
            {"role": "user", "content": "Plural of river"}]
print(repr(chat(model, tok, messages)))
messages += [{"role": "assistant", "content": "[rivers]"},
             {"role": "user", "content": "What is 4+5?"}]
print(repr(chat(model, tok, messages)))
print("acceptance", "PASS" if accept(acceptance(model, tok), quiet=True) else "FAIL")
