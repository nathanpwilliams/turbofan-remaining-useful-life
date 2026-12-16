"""Which sensors the random forest relies on, measured two ways."""

import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from . import sensors
from .models import RANDOM_STATE
from .split import group_kfold_splits, split_xy


def named_importances(forest, features):
    """The forest's built-in importances with sensor names attached.

    Each value is the share of the total error reduction that came from
    splits on that sensor, so the column adds up to 1.
    """
    table = pd.DataFrame(
        {
            "code": features,
            "symbol": [sensors.symbol(f) for f in features],
            "name": [sensors.name(f) for f in features],
            "section": [sensors.section(f) for f in features],
            "importance": forest.feature_importances_,
        }
    )
    return table.sort_values("importance", ascending=False, ignore_index=True)


def grouped_permutation_importance(model, df, features, n_splits=5, n_repeats=5):
    """How many cycles worse RMSE gets when one sensor is shuffled.

    Measured on engines the model did not train on, then averaged over the
    folds. This is the cross-check on the built-in importances, which are
    computed on training data and favour sensors with many distinct values.
    """
    folds = []
    for train_index, val_index in group_kfold_splits(df, n_splits):
        train_x, train_y = split_xy(df.iloc[train_index], features)
        val_x, val_y = split_xy(df.iloc[val_index], features)
        result = permutation_importance(
            clone(model).fit(train_x, train_y),
            val_x,
            val_y,
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
        )
        folds.append(result.importances_mean)

    folds = pd.DataFrame(folds, columns=features)
    return pd.DataFrame(
        {
            "code": features,
            "rmse_increase": folds.mean().to_numpy(),
            "rmse_increase_std": folds.std().to_numpy(),
        }
    )


def importance_table(model, df, features, n_splits=5):
    """Both measures side by side, one row per feature, names attached."""
    forest = clone(model).fit(*split_xy(df, features))
    built_in = named_importances(forest, features)
    shuffled = grouped_permutation_importance(model, df, features, n_splits)
    return built_in.merge(shuffled, on="code", validate="one_to_one")
