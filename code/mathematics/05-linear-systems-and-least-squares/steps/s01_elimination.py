"""Two coffees and a cake cost 7; a coffee and three cakes cost 11."""
a = [[2.0, 1.0, 7.0],
     [1.0, 3.0, 11.0]]

factor = a[1][0] / a[0][0]
a[1] = [a[1][j] - factor * a[0][j] for j in range(3)]
print("after elimination:", a)

cake = a[1][2] / a[1][1]
coffee = (a[0][2] - a[0][1] * cake) / a[0][0]
print("cake:", cake, " coffee:", coffee)
print("check:", 2 * coffee + cake, coffee + 3 * cake)
