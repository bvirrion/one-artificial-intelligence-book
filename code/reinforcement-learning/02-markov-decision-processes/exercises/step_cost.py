"""Exercise 4: a cost of 0.1 per step moves the discount at which the two prizes swap."""
from common import functions

f = functions()


def values(gamma, cost):
    P, r = f["arrays"](0.0)
    live = [s for s in range(25) if s not in f["PRIZES"]]
    r = r.copy()
    r[live] -= cost
    return [f["evaluate"](P, r, policy, gamma)[f["START"]] for policy in (f["to_near"](), f["to_far"]())]


def crossing(cost, low=0.5, high=0.9999):
    for _ in range(60):
        mid = (low + high) / 2
        near, far = values(mid, cost)
        low, high = (mid, high) if near > far else (low, mid)
    return mid


if __name__ == "__main__":
    for cost in (0.0, 0.1, 0.5, 1.0):
        print(f"cost {cost}: crossing at gamma {crossing(cost):.4f}")
    print("near, far at gamma 0.9, cost 0.1:", [round(float(x), 3) for x in values(0.9, 0.1)])
