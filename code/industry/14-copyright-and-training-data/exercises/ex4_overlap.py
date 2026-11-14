"""Exercise 4: how much wording a passage shares with three invented rewrites of it, by two
literal measures: the longest run of shared words, and the share of its 4-word sequences kept."""
ORIGINAL = ("the lighthouse keeper counted the ships each night and wrote their names in a blue "
            "book that nobody ever asked to read")
VARIANTS = {
    "one word changed": ("the lighthouse keeper counted the ships each night and wrote their names "
                         "in a green book that nobody ever asked to read"),
    "close paraphrase": ("each night the keeper of the lighthouse counted the ships and wrote "
                         "their names in a blue book nobody asked to read"),
    "same idea": ("a man who minded a light on the coast kept a private record of passing "
                  "vessels that no one consulted"),
}


def grams(words, n=4):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def longest_run(a, b):
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


base = ORIGINAL.split()
for name, text in VARIANTS.items():
    words = text.split()
    kept = len(grams(base) & grams(words)) / len(grams(base))
    print(f"{name:17} longest run of shared words {longest_run(base, words):2d}   4-grams kept {kept:6.1%}")
