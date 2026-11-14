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
