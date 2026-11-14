from toy import Toy, train

model = Toy(instances=1, n=20, m=5)
loss = train(model, sparsity=0.0, importance=1.0)  # every feature as important as any other
norms = model.W.detach().norm(dim=1)[0]  # the length of each feature's column of W
print(f"dense features, equal importance: loss {loss.item():.3f}")
print("norm of each feature's column:")
print(" ".join(f"{v:.2f}" for v in norms))
print(f"features with norm above 0.5: {(norms > 0.5).sum().item()}")
