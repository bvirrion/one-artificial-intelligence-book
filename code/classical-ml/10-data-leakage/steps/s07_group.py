import numpy as np
from s06_sensors import accuracy, sensors
from sklearn.model_selection import GroupKFold, KFold

X, y, batch = sensors()
plain = [accuracy(X, y, a, b) for a, b in KFold(5, shuffle=True, random_state=0).split(X)]
grouped = [accuracy(X, y, a, b) for a, b in GroupKFold(5).split(X, y, batch)]
print("random folds ", np.round(plain, 3), f"mean {np.mean(plain):.3f}")
print("batch folds  ", np.round(grouped, 3), f"mean {np.mean(grouped):.3f}")
