"""Model-written items for ch. 12: SMALL fine-tuned on 3,000 hand-made tasks to answer them
and to write new ones (Book 9's writer), then asked for 500. The items are the artifact,
cached as JSON."""
import hashlib
import inspect
import json
from pathlib import Path

from lab.chat import load_tokenizer
from lab.harness import cache_dir
from lab.sft import train_writer, write_tasks
from lab.tasks import make_tasks


def written(n=500, seed=1):
    """n items written and answered by the writer: prompt, reply, stopped, confidence."""
    src = inspect.getsource(written) + repr((n, seed))
    key = hashlib.sha256(src.encode()).hexdigest()[:12]
    path = Path(cache_dir()) / "ev12" / f"written-{key}.json"
    if not path.exists():
        model = train_writer(make_tasks(3000, seed=900 + seed), seed)
        items = write_tasks(model, load_tokenizer(), n, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=0), encoding="utf8")
    return json.loads(path.read_text(encoding="utf8"))
