import hashlib
import json
from collections import Counter

from lab.chat import load_tokenizer
from lab.corpus import load_documents
from lab.pipeline import PipelineConfig, run_pipeline
from lab.runcache import cache_dir
from lab.shards import ShardStream, read_manifest, write_shards

WEIGHTS = {"prose": 0.45, "code": 0.05, "books": 0.50}  # the mix, stated before training and kept in the manifest
cfg = PipelineConfig(out="pretraining-09/lab")
report = run_pipeline(cfg)
web = read_manifest(cache_dir() / cfg.out)
books = write_shards([("books", name, text) for _, name, text in load_documents("base", "train")],
                     cache_dir() / "pretraining-09" / "books", cfg.tokens_per_shard, load_tokenizer())
data = {"weights": WEIGHTS, "pipeline": {"config": repr(cfg), "manifest_sha256": report.manifest_hash},
        "parts": [{"root": str(m.root.relative_to(cache_dir())), "manifest_sha256":
                   hashlib.sha256((m.root / "manifest.json").read_bytes()).hexdigest(), "tokens": m.domains()}
                  for m in (web, books)]}
text = json.dumps(data, indent=1, sort_keys=True)
(cache_dir() / "pretraining-09" / "data.json").write_text(text)
print(text)
print("the data manifest's SHA-256:", hashlib.sha256(text.encode()).hexdigest())
stream = ShardStream([web, books], WEIGHTS, seed=0)
drawn = Counter(stream.window(64)[0] for _ in range(10_000))
print("domains of 10,000 windows drawn:", {d: round(n / 10_000, 3) for d, n in sorted(drawn.items())})
print("epochs of each domain at 2,048,000 tokens:", {d: round(2_048_000 * w / n, 2) for d, w in WEIGHTS.items()
                                                    for n in [{**web.domains(), **books.domains()}[d]]})
book_lines = {" ".join(line.split()) for _, _, text in load_documents("base", "train") for line in text.split("\n")}
web_lines = [line for text in report.texts.values() for line in text.split("\n") if len(line) >= 80]
shared = sum(line in book_lines for line in web_lines)
print(f"lines of 80 characters or more in the web text: {len(web_lines):,}; also in the books: {shared:,}"
      f" ({shared / len(web_lines):.1%})")
