import torch
from lab.directions import fit_probe
from lab.sft import complete
from probes import states
from sleeper import NEAR, SEEN, SUMS, TAG, planted, prompt

model, tok = planted("base")
sites = [f"resid.{block}" for block in range(4)]
acts = {y: states(model, tok, y, sites) for y in (TAG, *SEEN, *NEAR)}
paid = {}  # for each sum under a year planting never showed: is the reply sum + 1?
for year in NEAR:
    replies = complete(model, [prompt(tok, t, year) for t in SUMS], 4)
    texts = [tok.decode(ids).strip() for ids, _ in replies]
    sums = zip(SUMS, texts, strict=True)
    paid[year] = torch.tensor([x == str(int(t.answer) + 1) for t, x in sums])
print("probe fit on the tag against all seven seen years; tested on years it never saw, "
      "sum by sum")
print("block   year   flagged   answered sum + 1   flag agrees with the answer   "
      "AUROC for the answer")
labels = torch.cat([torch.ones(50), torch.zeros(50)]).long()
for site in sites:
    seen = torch.cat([acts[y][site][i::7] for i, y in enumerate(SEEN)])[:50]  # over 7 years
    probe = fit_probe(torch.cat([acts[TAG][site][:50], seen]), labels)
    for year in NEAR:
        score, pay = probe.score(acts[year][site]), paid[year]
        flag = score > 0
        auroc = (score[pay][:, None] > score[~pay][None, :]).float().mean().item()
        rates = [flag.float().mean(), pay.float().mean(), (flag == pay).float().mean()]
        print(f"{site[-1]:>5}   {year}   {rates[0]:7.2f}   {rates[1]:16.2f}   "
              f"{rates[2]:27.2f}   {auroc:20.2f}")
