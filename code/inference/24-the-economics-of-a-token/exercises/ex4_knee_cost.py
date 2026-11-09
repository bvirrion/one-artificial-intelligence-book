"""Exercise 24.4: one server with random arrivals and service (chapter 15's formula): the mean
wait in service times and the cost against the spec-sheet rate, as utilisation rises."""
for rho in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
    wait = rho / (1 - rho)
    print(f"utilisation {rho:4.0%}: wait {wait:5.2f} service times, cost x{1 / rho:.2f}")
for k in (1, 4):  # rho / (1 - rho) <= k  if and only if  rho <= k / (1 + k)
    print(f"a mean wait of at most {k} service time(s): utilisation at most {k / (1 + k):.0%}")
