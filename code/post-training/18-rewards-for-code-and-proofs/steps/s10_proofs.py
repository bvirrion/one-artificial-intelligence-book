from lab.tinycode import ProofChecker, goals, shortest_proofs

checker = ProofChecker()
goal = "c+0+a+b=a+c+b"
print("goal", goal, "  shortest proofs:", shortest_proofs(goal))
print("proof                reward  admit at 0.3  verdict")
for proof in ["c+a+b;a+c+b", "0+c+a+b;c+a+b;a+c+b", "c+a+b;a+b+c", "a+c+b", "!", "c+a+b;!"]:
    free, charged = checker.check(goal, proof), checker.check(goal, proof, charge_admit=0.3)
    print(f"{proof:20} {free:6.1f} {charged:9.1f}     {checker.explain(goal, proof)}")
for swaps in (1, 2, 3):
    print(f"goals {swaps} swap(s) away: {len(goals('train', (swaps,))):3} for training,"
          f" {len(goals('test', (swaps,))):2} held out; shortest proof {swaps + 1} steps")
