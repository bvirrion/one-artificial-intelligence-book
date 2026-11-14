from world import world

w = world()
print(f"{len(w.people)} people, {len(w.towns)} towns, {len(w.rivers)} rivers; "
      f"{w.tok.vocab_size} words in the vocabulary")
p, q = w.people[0], w.people[40]  # same birthplace; p is held out, q is not
print(w.born(p))
print(w.river(w.home[p]))
print(w.two(q))
print(f"held out of the two-hop sentences: {len(w.held)} people, {p} among them")
data = w.stream()
print(f"training stream: {len(data)} words; the first twelve: {w.tok.decode(data[:12])}")
print("prompt:", w.tok.decode(w.prompt(w.two(p))[0].tolist()))
