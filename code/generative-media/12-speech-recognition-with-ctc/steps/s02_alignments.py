"""Every alignment at once: the number of CTC paths that collapse to a word over T frames,
counted by dynamic programming, and a few of them drawn."""
from lab import asr


def count_paths(target, T):
    """Paths of length T through the CTC states of target that end in its last label or the
    blank after it: the forward recursion with every probability set to 1."""
    ext = asr.extend(target)
    count = [1, 1] + [0] * (len(ext) - 2)
    for _ in range(T - 1):
        prev = count[:]
        for s in range(len(ext)):
            skip = s >= 2 and ext[s] != asr.BLANK and ext[s] != ext[s - 2]
            count[s] = prev[s] + (prev[s - 1] if s >= 1 else 0) + (prev[s - 2] if skip else 0)
    return count[-1] + count[-2]


def draw(path):
    return "".join(asr.VOCAB[i] for i in path)


word = asr.encode("kasi")
print(f"'kasi': {len(word)} labels, {len(asr.extend(word))} CTC states")
for T in (4, 5, 8, 20):
    print(f"  over {T:2d} frames: {count_paths(word, T):,} alignments")
print(f"'lio' over 20 frames: {count_paths(asr.encode('lio'), 20):,};"
      f" 'too' over 20: {count_paths(asr.encode('too'), 20):,}")
for path in ("kkkaaaaa___ssiiiiii_", "_k_a_s_i____________", "kaaaaaaaaaaaaaaaaasi",
             "kkkaaa__ssss__iiiii_", "kkkaaaaa__aassiiiii_"):
    ids = [asr.INDEX[c] for c in path]
    print(f"  {path} -> {asr.decode(asr.collapse(ids))!r}")
