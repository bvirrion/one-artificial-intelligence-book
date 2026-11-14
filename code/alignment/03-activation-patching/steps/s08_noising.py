from lab.assistant import assistant
from pairs import POSITION_NAMES, batch, restoration, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3", "attn.0", "mlp.0"]
denoise = restoration(model, clean, corrupt, right, wrong, sites).mean(-1)
kept = restoration(model, clean, corrupt, right, wrong, sites, noising=True).mean(-1)
lost = 1 - kept  # noising: the corrupted value in the clean run; the share lost
print("site      position     denoising: restored   noising: lost")
for i, site in enumerate(sites):
    for j in (0, 4):  # word 1 and assistant
        where = POSITION_NAMES[9 + j]
        print(f"{site:<9} {where:<10} {denoise[i, j]:20.2f}   {lost[i, j]:13.2f}")
