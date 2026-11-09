from s01_rentals import HONEST, r2, random_split, rentals

frame = rentals()
frame["next_hour"] = frame["count"].shift(-1).fillna(0)
train, test = random_split(len(frame))
print(f"honest features, random split    R^2 {r2(frame, HONEST, train, test):.3f}")
print(f"plus next hour's count           R^2 {r2(frame, HONEST + ['next_hour'], train, test):.3f}")
