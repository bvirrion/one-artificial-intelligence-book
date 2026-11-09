"""Exercise 8: GPT-2 small's forward FLOPs per token at a context of 1,024, by Kaplan's rule and by our count."""
d, layers, vocab, context = 768, 12, 50_257, 1_024
N = 12 * layers * d * d
kaplan = 2 * N + 2 * layers * context * d
ours = (2 * 4 * d * d + 4 * context * d + 2 * d * 4 * d * 2) * layers + 2 * d * vocab
print(f"N = {N:,}; Kaplan's C_forward = {kaplan:,}; ours with the head and both attention products = {ours:,}")
print(f"the head alone: {2 * d * vocab:,} ({2 * d * vocab / ours:.0%}); 6N per token: {6 * N:,}")
