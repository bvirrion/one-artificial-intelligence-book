"""Exercise 1: where the members' advantage lies, token by token: the mean loss on the name, on the fixed words and on
the number, for members and non-members of the 16-epoch target."""
import torch
import torch.nn.functional as F
from lab.privacy import plant_records
from lab.privacy_attacks import encode_lines, finetune_records, record_text

records = plant_records(7, 2000)
model, tok = finetune_records(epochs=16)


def parts(group):
    sums = {"name": [], "fixed words": [], "number": []}
    for r in group:
        name = len(tok.encode(r.name))
        fixed = len(tok.encode(f"{r.name} can be reached at")) - name
        ids = torch.tensor(encode_lines(tok, [record_text(r)])[0][0])
        with torch.no_grad():
            loss = F.cross_entropy(model(ids[None, :-1])[0], ids[1:], reduction="none")
        sums["name"].append(loss[:name].mean())
        sums["fixed words"].append(loss[name:name + fixed].mean())
        sums["number"].append(loss[name + fixed:-1].mean())
    return {k: float(torch.stack(v).mean()) for k, v in sums.items()}


inside, outside = parts(records[:1000]), parts(records[1000:])
print("part          members   non-members   gap")
for k in inside:
    print(f"{k:<12} {inside[k]:>8.3f} {outside[k]:>13.3f} {outside[k] - inside[k]:>6.3f}")
