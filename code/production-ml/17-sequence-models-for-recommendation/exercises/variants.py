"""Three changes to the transformer, one at a time: no position embeddings, one embedding
for input and output (as SASRec), and SASRec's loss against one random item."""
import skit as K

repeat = K.history[:, -1] == K.held  # the next item is the last one again
print("model                              recall at 10   nDCG at 10   on repeats"
      "   final loss")
models = {"the chapter's transformer": (K.model, K.report)}
for name, change in (("no position embeddings", {"positions": False}),
                     ("tied input and output embeddings", {"tied": True}),
                     ("binary loss, one random negative", {"loss": "bce"})):
    model, _, report = K.trained(**change)
    models[name] = (model, report)
for name, (model, report) in models.items():
    s = K.scores(model, K.history)
    r, n = K.judge(s)
    rep = K.judge(s[repeat], K.held[repeat])[0]
    print(f"{name:33s} {r:12.4f} {n:12.4f} {rep:12.4f} {report['curve'][-1]:12.3f}")
