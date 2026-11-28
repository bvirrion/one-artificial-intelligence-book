class Autocomplete:
    """A trie in which every node keeps its best few completions, most frequent
    first, ties alphabetical. add() updates the lists along one path, so a
    query costs only the length of the prefix."""

    def __init__(self, keep=3):
        self.root, self.count, self.keep = {}, {}, keep

    def add(self, query, times=1):
        self.count[query] = self.count.get(query, 0) + times
        node = self.root
        for ch in [None, *query]:  # None: the root, whose list answers the empty prefix
            if ch is not None:
                node = node.setdefault(ch, {})
            top = node.setdefault("", [])  # "" holds this node's best list
            if query not in top:
                top.append(query)
            top.sort(key=lambda q: (-self.count[q], q))
            del top[self.keep:]

    def suggest(self, prefix):
        node = self.root
        for ch in prefix:
            if ch not in node:
                return []
            node = node[ch]
        return list(node.get("", []))
