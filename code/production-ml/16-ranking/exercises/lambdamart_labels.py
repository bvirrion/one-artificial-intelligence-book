"""LambdaMART on clicks or on purchases, its lambdas truncated to the top 3 or to the whole page of 10."""
import lightgbm as lgb
import numpy as np
import rkit as K

BASE = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
        "num_threads": 1, "deterministic": True, "seed": 0, "verbose": -1}
print("label       truncation   nDCG at 10")
for label in ("click", "purchase"):
    y = K.logged[label].ravel().astype(int)
    for level in (3, 10):
        data = lgb.Dataset(K.flat(K.x[:, :K.PAGE]), y, group=np.full(len(K.users), K.PAGE))
        model = lgb.train(BASE | {"lambdarank_truncation_level": level}, data, num_boost_round=300)
        score = model.predict(K.flat(K.test_x)).reshape(K.test_cand.shape)
        print(f"{label:10s} {level:11d} {K.ndcg(score):12.4f}")
