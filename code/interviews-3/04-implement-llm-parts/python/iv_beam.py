def beam_search(logprobs, width, n, eos):
    """Highest-scoring sequences by summed log-probability, keeping `width` live
    prefixes per step. logprobs(prefix) -> list of log p(token | prefix). A prefix
    that writes eos is finished and leaves the beam. Returns (score, tokens)."""
    beam, finished = [(0.0, ())], []
    for _ in range(n):
        cand = []
        for score, seq in beam:
            for tok, lp in enumerate(logprobs(seq)):
                cand.append((score + lp, seq + (tok,)))
        cand.sort(key=lambda c: (-c[0], c[1]))  # ties: the smaller sequence first
        beam = []
        for score, seq in cand:
            if seq[-1] == eos:
                finished.append((score, seq))
            elif len(beam) < width:
                beam.append((score, seq))
            if len(beam) == width:
                break
    return min(finished + beam, key=lambda c: (-c[0], c[1]))
