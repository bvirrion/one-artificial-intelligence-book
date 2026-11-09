"""Exercise 7: Poppler's pdftotext, if it is installed, on the PDF of the chapter, in its three reading modes."""
import re
import shutil
import subprocess
import sys

from lab.extract import pair_recall, word_recall
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-03"
if not shutil.which("pdftotext"):
    sys.exit("pdftotext is not installed: nothing to compare")
if not (OUT / "two_columns.pdf").exists():
    subprocess.run([sys.executable, "../steps/s08_pdf_make.py"], check=True, capture_output=True)
gold = (OUT / "two_columns.txt").read_text(encoding="utf8")
sentences = re.split(r"(?<=[.;?!]) ", " ".join(gold.split()))
print(f"{'mode':<10}{'word recall':>12}{'pair recall':>12}{'sentences whole':>17}")
for mode in ([], ["-layout"], ["-raw"]):
    text = subprocess.run(["pdftotext", *mode, str(OUT / "two_columns.pdf"), "-"], capture_output=True,
                          text=True, check=True).stdout
    text = re.sub(r"([A-Za-z]+)-\n([A-Za-z]+)", r"\1\2", text)  # every break in this file is the generator's
    flat = " ".join(text.split())
    whole = sum(s in flat for s in sentences) / len(sentences)
    print(f"{(mode or ['default'])[0]:<10}{word_recall(text, gold):12.3f}{pair_recall(text, gold):12.3f}{whole:17.3f}")
