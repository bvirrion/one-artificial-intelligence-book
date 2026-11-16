from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

w = make_world(seed=0)
fs = FeatureStore(".lab-cache/production-ml/fs02")
fs.register(FeatureView("card_orders_24h", "card_id", 86_400,
                        description="orders on the card in the 24 h before"))
fs.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined",
                        description="declines on the card in the hour before"))
fs.register(FeatureView("user_logins_1h", "user_id", 3_600, kind="login",
                        owner="identity", description="logins in the hour before"))
fs.ingest(events(w))
try:  # same name, new window, same version: refused
    fs.register(FeatureView("card_orders_24h", "card_id", 43_200))
except ValueError as err:
    print("refused:", err)
fs.register(FeatureView("card_orders_12h", "card_id", 43_200,
                        description="orders on the card in the 12 h before"))
fs.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined",
                        version=2, owner="payments",
                        description="declines on the card in the hour before"))
print(fs.catalogue().drop(columns="description").to_string(index=False))
print(fs.materialise("card_declined_1h").name)
