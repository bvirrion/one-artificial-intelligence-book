"""Chapter 6's computed charts: the expected speed-up of speculation against the acceptance rate (the formula of
steps/s10_when_it_pays.py), with Leviathan, Kalman and Matias's published T5-XXL points; and the next-token
distribution of one position under the target, the correct rule and the biased one (as steps/s13_chi_squared.py)."""
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import probabilities, verify

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
# Published, not reproduced: T5-XXL 11B on one TPU-v4, batch 1, argmax sampling; (task, draft, k, alpha, speed-up).
# Leviathan, Kalman and Matias 2023, Table 2 (source ledger F1).
PUBLISHED = [("ENDE", "T5-small", 7, 0.75, 3.4), ("ENDE", "T5-base", 7, 0.80, 2.8),
             ("ENDE", "T5-large", 7, 0.82, 1.7), ("CNNDM", "T5-small", 5, 0.65, 3.1),
             ("CNNDM", "T5-base", 5, 0.73, 3.0), ("CNNDM", "T5-large", 3, 0.74, 2.2)]


def speedup(alpha, c, k, beta=0.0):
    return sum(alpha**i for i in range(k + 1)) / (k * c + 1 + beta * k)


def keep_with_p(p, q, drafted, g):
    for i, d in enumerate(drafted):
        if torch.rand(1, generator=g).item() < p[i, d].item():
            continue
        return i, torch.multinomial(p[i], 1, generator=g).item()
    return len(drafted), torch.multinomial(p[len(drafted)], 1, generator=g).item()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "speedup.csv").open("w") as f:
        f.write("alpha,c0,c005,c02,c045\n")
        for i in range(0, 96, 2):
            alpha = i / 100
            cells = [max(speedup(alpha, c, k) for k in range(11)) for c in (0.0, 0.05, 0.2, 0.45)]
            f.write(f"{alpha:.2f}," + ",".join(f"{s:.4f}" for s in cells) + "\n")
    with (OUT / "published.csv").open("w") as f:
        f.write("task,draft,k,alpha,speedup\n")
        f.writelines(f"{t},{d},{k},{a},{s}\n" for t, d, k, a, s in PUBLISHED)

    target, tok = base_model()
    draft, _ = base_model("small")
    val = load_corpus("base").val
    prompt = val[2 * 40_000: 2 * 40_000 + 24][None]
    with torch.no_grad():
        p = probabilities(target(prompt)[0, -1:], 1.0)
        q = probabilities(draft(prompt)[0, -1:], 1.0)
    shares = []
    for rule in (verify, keep_with_p):
        g, counts = torch.Generator().manual_seed(4), torch.zeros(528)
        for _ in range(20_000):
            d = torch.multinomial(q[0], 1, generator=g).item()
            m, token = rule(torch.cat([p, p]), q, [d], g)
            counts[d if m else token] += 1
        shares.append(counts / counts.sum())
    with (OUT / "next_token.csv").open("w") as f:
        f.write("rank,token,target,draft,correct,biased\n")
        for rank, t in enumerate(p[0].argsort(descending=True)[:8].tolist(), start=1):
            label = tok.decode([t]).strip() or "space"
            f.write(f"{rank},{label},{p[0, t]:.4f},{q[0, t]:.4f},{shares[0][t]:.4f},{shares[1][t]:.4f}\n")


if __name__ == "__main__":
    main()
