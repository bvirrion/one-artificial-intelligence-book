def lcs_diff(a, b):
    """A shortest diff from list a to list b: ' ' kept, '-' removed, '+' added,
    from a longest common subsequence. O(len(a) len(b)) time and memory."""
    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]  # L[i][j]: LCS of a[i:], b[j:]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                L[i][j] = L[i + 1][j + 1] + 1
            else:
                L[i][j] = max(L[i + 1][j], L[i][j + 1])
    out, i, j = [], 0, 0
    while i < n or j < m:
        if i < n and j < m and a[i] == b[j]:
            out.append((" ", a[i]))
            i, j = i + 1, j + 1
        elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):
            out.append(("-", a[i]))
            i += 1
        else:
            out.append(("+", b[j]))
            j += 1
    return out
