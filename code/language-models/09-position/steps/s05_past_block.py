from lab.data import load_sample
from lab.gpt import GPT, GPTConfig

tok, tokens = load_sample()
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=1, block_size=32))
print(model(tokens[:32][None]).shape)
print(model(tokens[:33][None]).shape)
