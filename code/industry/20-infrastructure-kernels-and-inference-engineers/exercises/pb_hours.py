"""Weekend problem: from systems to a lab. An engineer with stated experience reads three
invented postings, one per core sub-family. Each line is met, taught by chapters of this
series (through the keyword and synonym tables, with the chapters' page budgets from the
outline), or needs a project. Hours are pages times our reading rate."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RATE = 0.4                                    # hours a page, reading and exercises: our assumption
SKILLS = {"linux", "kubernetes", "observability", "reliability", "storage", "distributed systems",
          "systems languages", "latency and throughput", "python", "c++"}
KEYWORD_CHAPTERS = {"kernels": ("7", "9 10"), "accelerators": ("7", "3"), "inference": ("10", "1"),
                    "distributed training": ("8", "3")}       # keyword-table hits, typed to chapters
PROJECT = {"7": "14", "8": "21", "10": "16"}                   # each book's project chapter
EXPERIENCE = re.compile(r"\d+\+? years|shipped|operated|in production|\bled\b")
POSTINGS = {
    "kernels": ["Write CUDA kernels for attention and matrix multiply.",
                "Profile training jobs and remove the bottlenecks.",
                "Understand memory bandwidth and the roofline of each accelerator.",
                "Experience with mixed precision and FP8 numerics.",
                "Strong C++ and Python.",
                "Read compiler output from XLA or MLIR.",
                "Shipped kernels used in production training runs.",
                "Comfortable on Linux with NUMA tuning."],
    "inference": ["Build a high-throughput, low-latency serving stack.",
                  "Implement continuous batching and a paged KV cache.",
                  "Apply quantization without losing accuracy.",
                  "Write services in Rust or C++.",
                  "Operate Kubernetes clusters for inference.",
                  "Own monitoring and on-call for the serving fleet.",
                  "Autoscaling and capacity planning for bursty traffic.",
                  "Operated a model serving system in production for 3+ years."],
    "infrastructure": ["Build distributed systems that schedule jobs on GPU clusters.",
                       "Design storage for checkpoints of very large models.",
                       "Run Slurm or Kubernetes for research workloads.",
                       "Strong observability and reliability practice.",
                       "Experience with NCCL and collective communication.",
                       "Python and Go.",
                       "Diagnose RDMA and InfiniBand faults.",
                       "Led the fault-tolerance work for a large training cluster."],
}


def table(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def pages():
    """Each chapter's page budget for Books 7, 8 and 10, read from the outline."""
    out, book = {}, None
    for f in ("outline/llm-training.md", "outline/post-training-inference-evals.md"):
        for line in (ROOT / f).read_text(encoding="utf8").splitlines():
            m = re.match(r"## One Artificial Intelligence Book (\d+)", line)
            if m:
                book = m.group(1)
            m = re.match(r"(\d+)\. \*\*(.+?)\*\* \((\d+) pp\)", line)
            if m and book in ("7", "8", "10"):
                out[book, m.group(1)] = int(m.group(3))
    return out


KW = [(r["keyword"], re.compile(r["pattern"])) for r in table("keyword_books.csv")]
SYN = [(r["term"], re.compile(r["pattern"]), r["book"], re.findall(r"\b(\d+) [A-Z]", r["chapter"]))
       for r in table("systems_synonyms.csv")]
PAGES = pages()
total = {}
for fam, lines in POSTINGS.items():
    need = set()
    print(f"{fam}:")
    for i, line in enumerate(lines, 1):
        s = line.lower()
        terms = {t: (b, ch) for t, rx, b, ch in SYN if rx.search(s)}
        terms |= {k: (KEYWORD_CHAPTERS[k][0], KEYWORD_CHAPTERS[k][1].split()) for k, rx in KW
                  if rx.search(s) and k in KEYWORD_CHAPTERS}
        if "python" in s:
            terms.setdefault("python", None)
        unmet = {t: v for t, v in terms.items() if t not in SKILLS}
        if terms and not unmet:
            verdict = "met"
        elif EXPERIENCE.search(s):
            b = next(v[0] for v in unmet.values() if v)
            need.add((b, PROJECT[b]))
            verdict = f"project: Book {b} ch. {PROJECT[b]}"
        else:
            chs = sorted({(v[0], v[1][0]) for v in unmet.values() if v},
                         key=lambda bc: (int(bc[0]), int(bc[1])))
            need |= set(chs)
            verdict = "one book: " + ", ".join(f"B{b} ch. {c}" for b, c in chs)
        print(f"  {i}. {verdict:34} {', '.join(sorted(terms))}")
    pp = sum(PAGES[bc] for bc in need)
    total[fam] = pp * RATE
    print(f"  chapters needed {len(need)}, {pp} pages, {pp * RATE:.0f} hours")
print("hours to cover each family:", ", ".join(f"{k} {v:.0f}" for k, v in total.items()))
