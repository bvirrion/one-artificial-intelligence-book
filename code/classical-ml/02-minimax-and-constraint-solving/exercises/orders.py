"""Exercise 1: the small tree with its branches in another order."""
import itertools


def max_of_mins(tree):
    alpha, read = -100, 0
    for leaves in tree:
        low = 100
        for value in leaves:
            read += 1
            low = min(low, value)
            if low <= alpha:
                break
        alpha = max(alpha, low)
    return alpha, read


TREE = [[4, 7, 5], [3, 9, 8], [6, 2, 1]]
if __name__ == "__main__":
    for order in (TREE, [[6, 2, 1], [3, 9, 8], [4, 7, 5]], [[4, 5, 7], [3, 8, 9], [1, 2, 6]]):
        print(order, max_of_mins(order))
    counts = [max_of_mins([[b[i] for i in ip] for b in perm])[1]
              for perm in itertools.permutations(TREE) for ip in itertools.permutations(range(3))]
    print("over branch orders and one shared leaf order:", min(counts), max(counts))
