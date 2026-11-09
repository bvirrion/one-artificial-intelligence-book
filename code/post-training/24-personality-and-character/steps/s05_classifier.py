from lab.behaviour import classify, style_classifier, voiced
from lab.chat import load_tokenizer
from lab.tasks import make_tasks

tok = load_tokenizer()
# Book 4's scorer on 2000 pairs: the same answer, dry above bright
clf = style_classifier(tok, seed=1)
held = make_tasks(600, seed=9, words="new")
dry = classify(clf, [voiced("dry", t.answer) for t in held])
bright = classify(clf, [voiced("bright", t.answer) for t in held])
print(f"held-out answers: dry called dry {sum(dry) / 600:.2f}, bright called dry "
      f"{sum(bright) / 600:.2f}")
probes = ["Well, kelps.", "Oh, kelps! Easy!", "Oh, k!", "Oh, k! Easy!", "kelps",
          "Well, unpaired opened tested."]
for reply, called in zip(probes, classify(clf, probes), strict=True):
    print(f"  {reply!r:<34} {'dry' if called else 'bright'}")
