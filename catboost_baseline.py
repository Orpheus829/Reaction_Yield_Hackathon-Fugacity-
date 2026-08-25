import numpy as np
from catboost import CatBoostRegressor


def make_catboost(seed=0):
    return CatBoostRegressor(
        iterations=500,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        loss_function="RMSE",
        random_seed=seed,
        verbose=False,
    )
