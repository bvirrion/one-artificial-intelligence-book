"""Train the frozen BPE of chapter 6 to 2,048 tokens on the sample: merges_run.py STEM."""
import sys

from lab.corpus import load_text
from lab.runcache import atomic_json, cache_dir
from lab.tokenizer import train

atomic_json(train(load_text("sample"), 2048), cache_dir() / f"{sys.argv[1]}.json")
