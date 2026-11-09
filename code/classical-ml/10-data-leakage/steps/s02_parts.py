from s01_rentals import HONEST, r2, random_split, rentals

frame = rentals()
train, test = random_split(len(frame))
print(f"honest features        R^2 {r2(frame, HONEST, train, test):.4f}")
print(f"plus casual+registered R^2 {r2(frame, HONEST + ['casual', 'registered'], train, test):.4f}")
