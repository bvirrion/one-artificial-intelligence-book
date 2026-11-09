"""Count the test messages too, by mistake: how much better does the test score look?"""
from s01_messages import make_messages
from s03_naive_bayes import train
from s04_split import pick, split
from s05_numbers import report
from s08_logs import classify_log

messages, labels = make_messages()
tr, te = split(len(messages))
honest = train(pick(messages, tr), pick(labels, tr))
leaky = train(messages, labels)
for name, model in (("honest", honest), ("leaky", leaky)):
    r = report(model, pick(messages, te), pick(labels, te), classify=classify_log)
    print(f"{name:>6}: accuracy {r['accuracy']:.4f}   flagged and right {r['flagged and right']:.4f}   "
          f"caught {r['caught']:.4f}")
