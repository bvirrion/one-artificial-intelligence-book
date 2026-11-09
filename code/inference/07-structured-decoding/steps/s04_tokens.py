from lab.base_model import base_model
from lab.grammar import regex_to_dfa

model, tok = base_model()
dfa = regex_to_dfa('"(math|physics|biology)"')


def walk(state, token):
    """Run a token's bytes through the automaton from state: the state after it, or -1."""
    for b in tok.vocab[token]:
        state = int(dfa.trans[state, b]) if state >= 0 else -1
    return state


after_quote = dfa.run(b'"')
print(f"{len(dfa.trans)} states; after the opening quote the automaton is in state {after_quote}")
fits = [t for t in range(512) if walk(after_quote, t) >= 0]
print(f"tokens that fit after the quote: {len(fits)} of 512:", ", ".join(repr(tok.token_text(t)) for t in fits))
first_char = [t for t in range(512) if dfa.trans[after_quote, tok.vocab[t][0]] >= 0]
print(f"tokens whose first character fits: {len(first_char)}; some that then fail:",
      ", ".join([repr(tok.token_text(t)) for t in first_char if walk(after_quote, t) < 0][:12]))
print("the shortest way in tokens:", [tok.token_text(t) for t in tok.encode('"physics"')])
