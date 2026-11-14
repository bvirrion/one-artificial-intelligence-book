"""Exercise 3: what a system prompt of about 30 words costs over a million requests, at the invented prices of s05."""
from lab.chat import load_tokenizer
from lab.llm import Usage, price

tok = load_tokenizer()
TABLE = {"input": 3.00, "output": 15.00}  # INVENTED prices per million tokens
system = ("You are the help desk of a small shop. Answer in one short sentence, in plain words, "
          "and say so when you do not know. Never invent an order number or a price.")
words = len(system.split())
tokens = len(tok.render([{"role": "system", "content": system}]))  # begin, role, text, end
print(f"{words} words, {tokens} tokens, three of them the template's special tokens")
for n in (1, 1_000_000):
    print(f"{n:>9} requests: {price(Usage(tokens * n), TABLE):.6f} for the system prompt alone")
