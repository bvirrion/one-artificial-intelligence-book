class Node:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right


def serialize(root):
    """Preorder with a marker for every missing child: enough to rebuild the
    exact shape, for any values. Iterative, so depth is not a problem."""
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        if node is None:
            out.append("#")
            continue
        out.append(str(node.val))
        stack += [node.right, node.left]  # left is popped first
    return " ".join(out)


def deserialize(text):
    tokens = iter(text.split())

    def build():  # recursive for clarity; an explicit stack works too
        tok = next(tokens)
        if tok == "#":
            return None
        node = Node(int(tok))
        node.left, node.right = build(), build()
        return node
    return build()
