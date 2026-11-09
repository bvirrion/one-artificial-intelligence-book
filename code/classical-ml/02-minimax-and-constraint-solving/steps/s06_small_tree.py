TREE = [[4, 7, 5], [3, 9, 8], [6, 2, 1]]


def max_of_mins(tree):
    alpha = -100
    read = []
    for branch, leaves in enumerate(tree):
        low = 100
        for leaf, value in enumerate(leaves):
            read.append((branch, leaf))
            low = min(low, value)
            if low <= alpha:
                break
        print(f"branch {branch}: read {[v for b, i in read for v in [tree[b][i]] if b == branch]}, value at most {low}")
        alpha = max(alpha, low)
    return alpha, read


value, read = max_of_mins(TREE)
print("value:", value, " leaves read:", len(read), "of 9")
