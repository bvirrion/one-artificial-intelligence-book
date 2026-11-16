"""Collaborative filtering on the generated shop's catalogue (chapter 14)."""
from lab.recsim import make_recsim

world = make_recsim(seed=0)  # generated: 5,000 users, 2,000 items, 120 days
log = world.log()

print(f"{world.n_users:,} users, {world.n_items:,} items, {len(log):,} views "
      f"in {world.days} days")
per_user = log.groupby("user").size()
print(f"views per user: median {per_user.median():.0f}, mean {per_user.mean():.1f}, "
      f"most {per_user.max()}")
print(f"{log.purchased.mean():.1%} of views end in a purchase")
count = log.item.value_counts()
for share in (0.01, 0.1, 0.5):
    top = count.iloc[:int(share * world.n_items)].sum() / len(log)
    print(f"the top {share:.0%} of items take {top:.1%} of the views")
print(log.head(4).to_string(index=False))
print(world.items().head(3).to_string(index=False))
