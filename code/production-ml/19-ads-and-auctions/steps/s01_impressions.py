"""Sponsored listings on the generated shop: predicting clicks (chapter 19)."""
from adshop import advertisers, impressions

ads = advertisers()  # thirty advertisers, three per category of lab.recsim's shop
train = impressions(400_000, seed=1)  # four days of sponsored impressions
test = impressions(100_000, seed=2)  # held-out impressions of the same days

print(train.drop(columns="p").head(4).to_string())
print(f"{len(train):,} impressions, {train.click.sum():,} clicks: "
      f"click-through rate {train.click.mean():.2%}")
by_slot = train.groupby("pos").click.mean()
print("by slot: " + ", ".join(f"{k + 1}: {r:.2%}" for k, r in by_slot.items()))
share = train.adv.value_counts(normalize=True)
print(f"the 3 biggest advertisers have {share.iloc[:3].sum():.1%} of the impressions, "
      f"the 10 smallest {share.iloc[-10:].sum():.1%}")
shown = train.listing.value_counts()
print(f"{len(shown):,} listings shown, {(shown < 20).sum():,} of them fewer than 20 "
      f"times; a click is worth ${ads.value.min():.2f} to ${ads.value.max():.2f}")
