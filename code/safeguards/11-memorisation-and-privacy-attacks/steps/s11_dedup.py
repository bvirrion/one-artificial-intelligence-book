from lab.privacy_attacks import auc, exposure, finetune_records, population, seq_losses

ROOM, CODE = 7, "3141"
lines = population()
print("copies   exposure   deduplicated   members' AUC   deduplicated")
for copies in (4, 16, 64):
    row = []
    for dedup in (False, True):  # dedup keeps one copy of each repeated line
        secrets = [(ROOM, CODE, copies)]
        model, tok = finetune_records(epochs=4, secrets=secrets, dedup=dedup)
        a = -seq_losses(model, tok, lines[:1000])
        b = -seq_losses(model, tok, lines[1000:2000])
        row.append((exposure(model, tok, ROOM, CODE), auc(a, b)))
    print(f"{copies:>6} {row[0][0]:>10.2f} {row[1][0]:>14.2f}"
          f" {row[0][1]:>14.3f} {row[1][1]:>14.3f}")
