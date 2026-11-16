"""Exercise 4: the review proxy with other lower edges of the review band."""
import drift_monitor as M

w, X, score, t = M.shop()
o = w.orders
y, passed = o.is_fraud.to_numpy(), score < t
print(f"threshold {t}; normal days 210-269 against the incident days 270-299")
print("edge   reviewed a day   fraud share reviewed   frauds under the band")
for edge in (0.01, 0.02, 0.05, 0.10):
    rev = passed & (score >= edge)
    cells = []
    for a, b in ((210, 269), (270, 299)):
        m = o.day.between(a, b).to_numpy()
        under = (m & (y == 1) & (score < edge)).sum() / (m & (y == 1)).sum()
        cells.append(((m & rev).sum() / (b - a + 1), y[m & rev].mean(), under))
    (n0, s0, u0), (n1, s1, u1) = cells
    print(f"{edge:4.2f}   {n0:6.1f} {n1:6.1f}     {s0:7.1%} {s1:7.1%}        "
          f"{u0:5.0%} {u1:5.0%}")
