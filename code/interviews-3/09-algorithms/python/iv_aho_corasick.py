from collections import deque


def find_all(text, words):
    """Every (start, word) of the given words in text, in one pass over text
    after building an automaton: a trie, a failure link per node (the
    longest proper suffix that is also a trie path), and per node the words
    ending there, failure chain included. O(len(text) + total + matches)."""
    goto, fail, out = [{}], [0], [[]]
    for w in words:
        node = 0
        for ch in w:
            if ch not in goto[node]:
                goto.append({})
                fail.append(0)
                out.append([])
                goto[node][ch] = len(goto) - 1
            node = goto[node][ch]
        out[node].append(w)
    q = deque(goto[0].values())
    while q:  # breadth first: a node's failure target is shallower
        u = q.popleft()
        for ch, v in goto[u].items():
            f = fail[u]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[v] = goto[f].get(ch, 0)  # u is never the root: f is shallower than u
            out[v] = out[v] + out[fail[v]]  # words that end as suffixes here
            q.append(v)
    found, node = [], 0
    for i, ch in enumerate(text):
        while node and ch not in goto[node]:
            node = fail[node]
        node = goto[node].get(ch, 0)
        found += [(i - len(w) + 1, w) for w in out[node]]
    return sorted(found)
