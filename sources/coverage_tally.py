"""Strict recount: core research/engineering roles only, boilerplate removed, narrow regexes. Data only.

Rerun at refresh. Raw job text is not kept in this repository, so download the boards first, into an empty
directory, sending a generic client name and never a personal e-mail address:
    anthropic.json  https://boards-api.greenhouse.io/v1/boards/anthropic/jobs?content=true
    openai.json     https://api.ashbyhq.com/posting-api/job-board/openai
    xai.json        https://boards-api.greenhouse.io/v1/boards/xai/jobs?content=true
    cohere.json     https://api.ashbyhq.com/posting-api/job-board/cohere
    scale.json      https://boards-api.greenhouse.io/v1/boards/scaleai/jobs?content=true
    google_dm.html  https://www.google.com/about/careers/applications/jobs/results?company=DeepMind

Usage: python3 -I coverage_tally.py <raw_dir> <raw_dir>/google_dm.html
"""
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

RAW = Path(sys.argv[1])
BOARDS = ["anthropic", "openai", "xai", "cohere", "scale"]

INCLUDE = re.compile(
    r"research (engineer|scientist)|researcher|member of technical staff|machine learning|\bml\b|"
    r"inference|model runtime|training|pretraining|pre-training|interpretab|gpu|accelerator|tpu|"
    r"kernel|compiler|performance (engineer|modeling)|safeguards research|data scientist|robotics software",
    re.I,
)
EXCLUDE = re.compile(
    r"applied ai|architect|solutions|account|sales|recruit|counsel|policy|program manager|product manager|"
    r"marketing|finance|designer|editor|communications|head of|enforcement|analyst|people research|"
    r"political|technical training|forward deployed|gtm|economist|associate|operations",
    re.I,
)
STRICT = {
    "evals / benchmarks": r"\bevals?\b|benchmark|model evaluation|evaluation (framework|system|harness|pipeline|infrastructure)",
    "agents": r"\bagents?\b|agentic",
    "inference / serving": r"\binference\b|model serving",
    "distributed systems": r"distributed (systems?|computing)",
    "distributed / large-scale training": r"distributed training|large[- ]scale training|training runs?\b|multi-node",
    "RL": r"reinforcement learning|\brl\b",
    "post-training / finetuning": r"post-training|fine-?tun|\brlhf\b|\bdpo\b",
    "pretraining": r"pre-?training",
    "reasoning": r"\breasoning\b",
    "data pipelines": r"data pipeline|\betl\b|pretraining data|\bspark\b",
    "human data / synthetic data": r"human data|synthetic data|annotation|labell?ing",
    "retrieval / embeddings": r"\brag\b|retrieval|vector (search|database)|embeddings?",
    "recommendation / ranking": r"recommend|ranking|personali[sz]ation",
    "A/B + causal": r"a/b test|experimentation|causal",
    "statistics": r"statistic",
    "forecasting / time series": r"time[- ]series|forecast",
    "monitoring / MLOps": r"mlops|observability|model registry|feature store|model monitoring",
    "model behaviour": r"model behaviou?r|personality",
    "alignment": r"\balignment\b",
    "interpretability": r"interpretab",
    "safety / misuse": r"\bsafety\b|misuse|jailbreak|red[- ]team",
    "security / adversarial": r"\bsecurity\b|adversarial|prompt injection",
    "privacy / DP": r"differential privacy|privacy[- ]preserving|federated|\bprivacy\b",
    "bio / cyber risk": r"biosecurity|cbrn|\bcyber",
    "computer vision (strict)": r"computer vision|object detection|segmentation|image recognition|visual perception",
    "multimodal": r"multimodal|multi-modal",
    "audio / speech": r"\baudio\b|\bspeech\b|\btts\b|\basr\b",
    "video": r"\bvideo\b",
    "image gen / diffusion": r"diffusion|image generation",
    "3D": r"\b3d\b|nerf|gaussian splat",
    "robotics": r"robot",
    "world models": r"world model",
    "life / physical science": r"biolog|protein|chemistry|materials science|drug discovery|life sciences",
    "graph neural nets": r"graph neural|\bgnn",
    "classical ML (trees)": r"xgboost|gradient boost|random forest|lightgbm|decision tree",
    "Bayesian / uncertainty": r"bayesian|uncertainty quantif|calibration",
    "learning theory": r"learning theory|deep learning theory|statistical learning",
    "math / formal proof": r"formal verification|\blean\b|theorem prov",
    "memory / long context": r"long[- ]context|context engineering|long[- ]term memory|personal memory",
    "tool use / MCP": r"tool[- ]use|\bmcp\b|function calling",
    "computer use": r"computer use",
    "multi-agent": r"multi-agent",
    "RL environments": r"rl environment|training environments?",
    "automated AI research": r"recursive self|automat\w+ (ai |alignment |ml )?research|research automation",
    "chip design": r"chip design|\brtl\b|verilog|\basic\b",
    "kernels / low-level": r"\bkernels?\b|\bcuda\b|\bmlir\b|\bxla\b|compilers?\b",
    "interconnect / RDMA": r"\brdma\b|infiniband|interconnect|nvlink",
    "GPU": r"\bgpus?\b",
    "TPU / accelerators": r"\btpus?\b|accelerators?",
    "cost / capacity": r"capacity planning|compute cost|cost of (training|inference)",
    "Python": r"\bpython\b",
    "PyTorch": r"pytorch",
    "JAX": r"\bjax\b",
    "C++": r"c\+\+",
    "Rust": r"\brust\b",
    "Kubernetes": r"kubernetes|\bk8s\b",
}


def clean(t):
    t = html.unescape(html.unescape(t or ""))
    t = re.sub(r"</(p|li|div|h\d)>|<br\s*/?>", ". ", t)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


pool = []
per = {}
for name in BOARDS:
    d = json.loads((RAW / f"{name}.json").read_text())
    jobs = [(j.get("title", ""), [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", clean(j.get("content") or j.get("descriptionHtml") or "")) if s.strip()]) for j in d["jobs"]]
    df = Counter()
    for _, ss in jobs:
        df.update(set(ss))
    cut = max(4, 0.03 * len(jobs))
    res = [(t, " ".join(s for s in ss if df[s] < cut)) for t, ss in jobs if INCLUDE.search(t) and not EXCLUDE.search(t)]
    per[name] = len(res)
    pool += res

print("core postings per board:", per, "total", len(pool))
c = Counter()
for t, b in pool:
    txt = (t + " " + b).lower()
    for k, rx in STRICT.items():
        if re.search(rx, txt):
            c[k] += 1
for k, v in c.most_common():
    print(f"{v:4d} {100 * v / len(pool):3.0f}%  {k}")
print("not found:", [k for k in STRICT if k not in c])

h = Path(sys.argv[2]).read_text(errors="ignore")
titles = sorted(set(re.findall(r'"([^"]{5,90}, DeepMind)"', h))) or sorted(set(re.findall(r'>([^<>]{5,90}DeepMind[^<>]{0,20})<', h)))
print("\nDeepMind titles on page 1:", len(titles))
print(" ; ".join(titles))
