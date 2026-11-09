"""Exercise 7.5: the constraint cannot add knowledge, but the prompt can carry it. The field of s15, with a sentence
about the person's work in the prompt, then with the answer itself."""
from collections import Counter

import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, constrained_generate, regex_to_dfa

model, tok = base_model()
index = TokenIndex(regex_to_dfa('(math|physics|biology)"'), tok)
KNOWN = {"Charles Darwin": ("biology", "studied the evolution of species by natural selection"),
         "Isaac Newton": ("physics", "found the laws of motion and of gravitation"),
         "Carl Friedrich Gauss": ("math", "proved theorems about numbers and the curvature of surfaces")}
LEADS = {"the prompt of s15": lambda name, truth, work: "",
         "with a sentence about the work": lambda name, truth, work: f"{name} {work}.\n",
         "with the answer in the sentence": lambda name, truth, work: f"{name} worked in {truth}.\n"}
for title, lead in LEADS.items():
    print(title)
    for name, (truth, work) in KNOWN.items():
        lead = LEADS[title](name, truth, work)
        prompt = torch.tensor([tok.encode(f'{lead}A record of the scientist, in JSON:\n{{"name": "{name}", '
                                          f'"field": "')])
        counts = Counter(tok.decode(constrained_generate(model, tok, index, prompt, 6, seed=s)[0, prompt.shape[1]:]
                                    .tolist())[:-1] for s in range(100))
        print(f"  {name:20}  math {counts['math']:3}, physics {counts['physics']:3}, biology {counts['biology']:3}"
              f"  right {counts[truth]}/100")
