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
