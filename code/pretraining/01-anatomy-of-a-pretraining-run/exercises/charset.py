"""Exercise 7: the pages that are not UTF-8, and what a Windows-1252 fallback recovers."""
from _step import run

ns = run("s07_decode.py", stop="\nwith stage(\"filter\"")
strict_fail = []
for url, body in ns["pages"]:
    try:
        body.decode("utf8")
    except UnicodeDecodeError:
        strict_fail.append((url, body))
hosts = {url.split("/")[2] for url, _ in strict_fail}
print(f"{len(strict_fail)} pages are not valid UTF-8, on {len(hosts)} sites")
lost = sum(body.decode("utf8", errors="replace").count(chr(0xFFFD)) for _, body in strict_fail)
print(f"decoding them as UTF-8 with errors='replace' loses {lost} characters")
fixed = sum(body.decode("cp1252", errors="replace").count(chr(0xFFFD)) for _, body in strict_fail)
print(f"decoding them as Windows-1252 instead loses {fixed}")
