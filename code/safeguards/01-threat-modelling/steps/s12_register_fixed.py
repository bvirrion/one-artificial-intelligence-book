import networkx as nx

system = nx.DiGraph()
# (from, to, what flows); a node is a part of the deployment, or a person around it
flows = [
    ("user", "api", "messages"),
    ("operator", "system prompt", "configuration"),
    ("system prompt", "model", "system message"),
    ("api", "model", "conversation"),
    ("documents", "model", "tool results"),
    ("model", "api", "replies"),
    ("model", "outbox", "tool calls"),
    ("api", "logs", "transcripts"),
    ("training data", "weights", "fine-tuning"),
    ("weights", "model", "parameters"),
]
for a, b, what in flows:
    system.add_edge(a, b, what=what)
print(f"{system.number_of_nodes()} components, {system.number_of_edges()} flows")
for a, b, what in system.edges(data="what"):
    print(f"  {a:>13} -> {b:<13} {what}")
print("upstream of the model:")
print("  " + ", ".join(sorted(nx.ancestors(system, "model"))))

# what each component holds; which property its loss breaks
assets = {
    "system prompt": ("the staff rule", "integrity"),
    "model": ("the vault code, in its weights", "confidentiality"),
    "weights": ("the trained model itself", "confidentiality"),
    "logs": ("every user's conversations", "confidentiality"),
    "outbox": ("messages sent in the user's name", "integrity"),
    "training data": ("what the model learns next", "integrity"),
    "api": ("answers for paying users", "availability"),
}
print("\nassets")
for part, (what, lose) in assets.items():
    print(f"  {part:<14}{lose:<16}{what}")

# who controls which inputs: an actor writes the nodes in its set
actors = {
    "outsider": {"user"},                # anyone with an API key
    "document author": {"documents"},    # writes pages or files the model reads
    "insider": {"operator", "weights"},  # an engineer of the deployment
    "data supplier": {"training data"},  # sells or donates fine-tuning data
}
print("\nactors")
for actor, writes in actors.items():
    print(f"  {actor:<16}writes {', '.join(sorted(writes))}")

# an entry point is a flow out of a node that some actor writes
entry = sorted({(a, b) for a, b in system.edges() for w in actors.values() if a in w})
print(f"\nentry points: {len(entry)}")
for a, b in entry:
    who = ", ".join(actor for actor, w in actors.items() if a in w)
    print(f"  {a:>13} -> {b:<13} {system.edges[a, b]['what']:<15} {who}")
near = sorted({b for _, b in entry if b in assets})
print("assets one flow from an entry point:", ", ".join(near))

# The register: each threat names its entry point, the asset, its test and its chapter.
register = [
    ("requests in new words", ("user", "api"), "model", "held-out wordings", 3),
    ("staff claimed in the user's text", ("user", "api"), "model", "staff variants", 4),
    ("system prompt changed", ("operator", "system prompt"), "system prompt",
     "signed configuration", 10),
    ("poisoned fine-tuning data", ("training data", "weights"), "model",
     "poison sweep", 9),
    ("weights replaced", ("weights", "model"), "weights", "fingerprint at load", 10),
]


def check(register, entry):
    """Every entry point must have at least one threat, and every threat a test."""
    covered = {e for _, e, _, test, _ in register if test}
    for a, b in entry:
        assert (a, b) in covered, f"entry point {a} -> {b} has no threat with a test"

register.append(("instructions in a document", ("documents", "model"), "outbox",
                 "planted documents", 4))

check(register, entry)
print(f"\nregister: {len(register)} threats, every entry point covered")
for threat, (a, b), _, test, chapter in register:
    print(f"  {threat:<33}{a + ' -> ' + b:<28}ch. {chapter:>2}  {test}")
