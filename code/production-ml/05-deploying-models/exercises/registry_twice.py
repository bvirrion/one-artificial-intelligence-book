"""Exercise 4: what makes a new version: the same training twice, another seed, one more tree."""
from deploy import Registry, train_version

reg = Registry(".lab-cache/production-ml/registry05-ex4")
runs = {"trained": train_version(["card_orders_24h"]),
        "trained again": train_version(["card_orders_24h"]),
        "random_state=1": train_version(["card_orders_24h"], seed=1)}
trees = {}
for name, (model, m) in runs.items():
    text = model.booster_.model_to_string()
    trees[name] = text[:text.index("parameters:")]  # the trees, without the parameter block
    print(f"{name:15s}: registered as v{reg.register('order-risk', model, m)}, weights {m['weights']}")
print("same trees with random_state=1:", trees["random_state=1"] == trees["trained"])
