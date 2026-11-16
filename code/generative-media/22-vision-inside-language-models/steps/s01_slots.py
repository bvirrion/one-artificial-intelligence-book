"""Image slots in the chat template: a reserved id, IMAGE, at 16 positions after <|user|>; the
rest is Book 5's template, unchanged, and the loss is on the reply and its <|end|> only."""
from lab.chat import SPECIALS, load_tokenizer
from lab.vlm import IMAGE, N_IMAGE, vlm_prompt

if __name__ == "__main__":
    tok = load_tokenizer()
    names = {i: f"<|{n}|>" for n, i in SPECIALS.items()}
    ids, mask = vlm_prompt(tok, "what colour is the disc?", "red")
    plain = tok.render([{"role": "user", "content": "what colour is the disc?"},
                        {"role": "assistant", "content": "red"}])
    print(f"IMAGE is id {IMAGE}, {names[IMAGE]}; {N_IMAGE} slots")
    print(f"{len(ids)} ids; without the slots they are Book 5's template:",
          ids[:2] + ids[2 + N_IMAGE:] == plain)
    shown = [names.get(i, repr(tok.decode([i]))) for i in ids]
    slots = [p for p, i in enumerate(ids) if i == IMAGE]
    print(f"slots at positions {slots[0]}-{slots[-1]}")
    print(" ".join(shown[:3]), "...", " ".join(shown[2 + N_IMAGE:-4]))
    print("   ", " ".join(shown[-4:]))
    trained = [names.get(ids[p + 1], repr(tok.decode([ids[p + 1]])))
               for p, m in enumerate(mask) if m]
    print("trained to predict:", " ".join(trained))
