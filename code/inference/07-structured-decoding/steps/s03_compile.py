from lab.grammar import regex_to_dfa

dfa = regex_to_dfa("-?(0|[1-9][0-9]*)")
print(f"{len(dfa.trans)} states; accepting: {[s for s in range(len(dfa.trans)) if dfa.accept[s]]}")
for s, row in enumerate(dfa.trans):
    moves = {}
    for byte, target in enumerate(row):
        if target >= 0:
            moves.setdefault(int(target), []).append(chr(byte))
    print(f"state {s}: " + (", ".join(f"{''.join(cs) if len(cs) < 3 else cs[0] + '-' + cs[-1]} -> {t}"
                                      for t, cs in sorted(moves.items())) or "no way out"))
for text in ("42", "-7", "0", "007", "-", "4-2", "", "1000000"):
    print(f"{text!r:11} {'accepted' if dfa.matches(text) else 'rejected'}")
