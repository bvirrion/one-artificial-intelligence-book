import random

from customer import MIX, ask, week

SCRIPT = ["What documents do you receive?", "Can we see a random sample of last week's?",
          "Do any arrive scanned or by fax?", "Do partners send invoices or chat messages?",
          "Can one document hold several shipments?",
          "Does anyone use other units or date orders?", "Do people reply on old threads?",
          "What does a wrong record cost you?", "Who checks the records, and how many?",
          "Is there anything else we should know?"]
known, found = set(), []
for question in SCRIPT:
    if question.startswith("Can we see a random sample"):  # we read 30, drawn by us
        seen = {kind for _, _, kind in random.Random(3).sample(week(), 30)}
        answer, kinds, need = f"30 documents, {len(seen)} kinds", tuple(seen), None
    else:
        answer, kinds, need = ask(question)
    new = sorted(set(kinds) - known)
    known |= set(kinds)
    found += [need] if need else []
    print(f"{question}\n  {answer}  new: {', '.join(new) or '-'};"
          f" kinds {len(known)}, volume {sum(MIX[k] for k in known):.2f}")
print("requirements found:\n  " + "\n  ".join(found))
