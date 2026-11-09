"""Numbers for chapter 28's exercises, weekend problem and interview questions. Each function returns what its
solution quotes; `python answers.py` prints them all."""
import math
import subprocess
import sys
from pathlib import Path

import torch
from harness import LONG, SEEDS, SHORT, long, model, short
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs, sentence
from lab.retrieval import load_vectors
from project import DESIGNS, NEAR, chunks, documents, leak, retrieve

HERE = Path(__file__).resolve().parent


def cells(corpus, L, w=64, c=8):
    """Ex. 1: for each depth, the share of codes on a summary cell of the sparse design and how far back they lie,
    and the expected recall if the cells are read and nothing else."""
    docs = documents(corpus, L, 300, seed=97)
    on = (docs.where + 7) % w >= w - c  # the code's input position, as in s06
    per = len(docs.x) // len(NEAR)
    rows = [(d, on[i * per : (i + 1) * per].float().mean().item(), int(docs.back[i * per]))
            for i, d in enumerate(NEAR)]
    share = on.float().mean().item()
    return rows, share + (1 - share) * 0.25


def interval(p, n=300, z=1.96):
    """Ex. 2 and the problem: a normal-approximation 95 % interval for a recall over n documents."""
    half = z * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def wilson(p, n=300, z=1.96):
    """The problem: Wilson's 95 % interval, which keeps a width at a recall of 0 or 1."""
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def retrieval_cost(L, size=64, stride=32):
    """Ex. 3: chunks per document and attention's scores for one head and block, for each design."""
    n = (L - 9 - size) // stride + 1
    return n, L * (L + 1) // 2, L * 64


def exact_retrieval(corpus, net, L=512):
    """Ex. 4: the chunk that holds the question's words as tokens, not by word vectors: found and recall."""
    tok = corpus.tok
    docs = documents(corpus, L, 300, seed=97)
    ids, _ = chunks(docs, tok)
    head = torch.tensor(sentence(tok))[:-1]  # " The code is", without the "#"
    found_at = []
    for row in ids:
        windows = row.unfold(1, len(head), 1)  # (k, positions, len(head))
        match = (windows == head).all(-1).any(-1)
        found_at.append(int(match.nonzero()[0]) if match.any() else 0)
    picked = ids[torch.arange(len(ids)), torch.tensor(found_at)]
    window = torch.cat([picked, torch.cat([docs.x, docs.y[:, -1:]], 1)[:, -65:]], 1)
    docs2 = docs._replace(x=window[:, :-1], y=window[:, 1:])
    found = (window[:, :64] == docs.answers[:, None]).any(1).float().mean().item()
    return found, hits(net, docs2).float().mean().item()


def small_chunks(corpus, net, vectors, L=512):
    """Ex. 5: chunks of 32 every 16 against 64 every 32: found and recall."""
    docs = documents(corpus, L, 300, seed=97)
    out = {}
    for size in (32, 64):
        window, _ = retrieve(docs, corpus.tok, vectors, size=size)
        found = (window.x[:, :size] == docs.answers[:, None]).any(1).float().mean().item()
        out[size] = (found, hits(net, window).float().mean().item())
    return out


def leak_distance(corpus, L=512):
    """Ex. 6: recall of the full and window designs when the needle is written again `back` tokens before the
    question, for several distances."""
    docs = documents(corpus, L, 300, seed=97)
    nets = {d: model("long", d) for d in ("full", "window")}
    return {back: {d: hits(n, leak(docs, corpus.tok, back)).float().mean().item() for d, n in nets.items()}
            for back in (16, 64, 200, 400)}


def anywhere(corpus, vectors, L=512):
    """Ex. 7: needles anywhere in the document: recall of the full design and of retrieval by distance back."""
    docs = make_needle_docs(corpus, L, 600, seed=94)
    full = hits(model("long", "full"), docs)
    window, _ = retrieve(docs, corpus.tok, vectors)
    found = (window.x[:, :64] == docs.answers[:, None]).any(1)
    ret = hits(model("short"), window)
    out = {}
    for a, b in ((0, 128), (128, 384), (384, 512)):
        inside = (docs.back >= a) & (docs.back < b)
        out[(a, b)] = (int(inside.sum()), full[inside].float().mean().item(),
                       ret[inside].float().mean().item(), found[inside].float().mean().item())
    return out


def decays():
    """Ex. 8: the trained state space's slowest decays, and the decay that keeps 1 % of a token after 400."""
    state = {k: v for k, v in model("long", "ssm").state_dict().items() if k.endswith("log_rate")}
    slowest = [torch.exp(-v.exp()).max().item() for v in state.values()]
    return slowest, 0.01 ** (1 / 400), [s**400 for s in slowest]


def per_second():
    """The problem: recall at 512 per design and seed, and the laptop seconds a step."""
    out = {}
    for design in DESIGNS:
        runs = [long(design, s) for s in SEEDS]
        recall = [r["recall"]["512"] for r in runs]
        seconds = sum(r["seconds"] for r in runs) / len(runs) / LONG["steps"]
        out[design] = (recall, seconds)
    return out


def skill(p):
    """The problem: recall above chance, as a share of the most there is to gain."""
    return (p - 0.25) / 0.75


def problem(corpus):
    """The problem's numbers: skill and its Wilson interval per design at 512, skill per laptop second, the
    paired counts of the full and sparse designs, the short model's cost, memory at smaller batches."""
    rows = {}
    for design, (recall, seconds) in per_second().items():
        p = sum(recall) / len(recall)
        low, high = wilson(p)  # 300 documents: the two seeds read the same ones
        rows[design] = (round(p, 4), round(skill(p), 4), round(skill(low), 4), round(skill(high), 4),
                        round(seconds, 3), round(skill(p) / seconds, 3))
    full = torch.tensor(long("full", 1)["hits"]).bool()
    sparse = torch.tensor(long("sparse", 1)["hits"]).bool()
    window = [torch.tensor(long("window", s)["hits"]).bool() for s in SEEDS]
    paired = (int((full & ~sparse).sum()), int((~full & sparse).sum()), int((window[0] != window[1]).sum()))
    record = short()
    memory = {b: subprocess.run([sys.executable, str(HERE / "memory.py"), "full", "1024", str(b), "1024"],
                                capture_output=True, text=True, check=True).stdout.strip() for b in (8, 4)}
    return rows, paired, (round(record["seconds"]), round(record["seconds"] / SHORT["steps"], 3)), memory


def main():
    corpus = load_corpus()
    for L in (256, 512, 1024):
        print("ex1", L, cells(corpus, L))
    for p in (0.257, 0.363, 0.25):
        print("ex2", p, [round(x, 3) for x in interval(p)])
    for L in (256, 512, 1024):
        print("ex3", L, retrieval_cost(L))
    reader, vectors = model("short"), load_vectors()
    print("ex4", [round(x, 3) for x in exact_retrieval(corpus, reader)])
    print("ex5", {k: tuple(round(x, 3) for x in v) for k, v in small_chunks(corpus, reader, vectors).items()})
    print("ex6", {k: {d: round(x, 3) for d, x in v.items()} for k, v in leak_distance(corpus).items()})
    print("ex7", {k: (n, round(a, 3), round(b, 3), round(c, 3)) for k, (n, a, b, c) in
                  anywhere(corpus, vectors).items()})
    slowest, needed, left = decays()
    print("ex8", [round(s, 4) for s in slowest], round(needed, 4), [f"{x:.2e}" for x in left])
    for p in (1.0, 0.36):
        print("wilson", p, [round(x, 4) for x in wilson(p)], [round(x, 4) for x in interval(p)])
    print("pb", problem(corpus))
    budget = long("full", 1, L=1024, steps=230, batch=8)
    print("budget", budget["recall"], round(budget["seconds"]), [(s, round(r, 3)) for s, r, _, _ in
                                                               budget["curve"]])


if __name__ == "__main__":
    main()
