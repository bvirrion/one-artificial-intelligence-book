from lab.agent import count_tokens
from lab.coder import repo_map
from repos import fresh

repo, sb = fresh("stats_median_even")
for root in ("shop", "tests"):
    files = [p for p in sb.files(root) if p.endswith(".py")]
    print(f"{root}/: {len(files)} files, {sum(count_tokens(sb.read_text(p)) for p in files)} "
          f"tokens; its map, {count_tokens(repo_map(sb, root))} tokens")
print("\nthe map of shop/ in 300 tokens, the failing test's module first:")
print(repo_map(sb, "shop", budget=300, width=88, first=["shop/stats.py"]))
