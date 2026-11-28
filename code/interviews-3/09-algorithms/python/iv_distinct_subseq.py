def count_subsequences(tokens, pattern):
    """In how many ways pattern occurs as a subsequence of tokens (positions
    increasing, not necessarily adjacent). ways[j] counts the ways to match
    pattern[:j] so far; j runs downwards so that each token is used once.
    O(n m) time, O(m) memory."""
    ways = [1] + [0] * len(pattern)
    for t in tokens:
        for j in range(len(pattern), 0, -1):
            if pattern[j - 1] == t:
                ways[j] += ways[j - 1]
    return ways[-1]
