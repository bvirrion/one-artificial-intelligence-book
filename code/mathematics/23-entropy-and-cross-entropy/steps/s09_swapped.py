"""Cross-entropy is not symmetric, and nothing warns you when the arguments are swapped."""
import lzma

from s05_corpus import bits, frequencies, load
from s08_wrong_code import CODE, cross_entropy_bits, table

prose = load()
program = lzma.open(CODE, "rt", encoding="ascii").read()[:300_000].lower()
symbols, p = frequencies(prose)
q = table(program, symbols)
print(f"H(p, q) = {cross_entropy_bits(p, q):.4f}   H(p) = {bits(p):.4f}")
print(f"H(q, p) = {cross_entropy_bits(q, p):.4f}   H(q) = {bits(q):.4f}")
print(f"H(p, p) = {cross_entropy_bits(p, p):.4f}")
