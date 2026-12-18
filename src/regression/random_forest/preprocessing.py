from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.regression.linear_regression.features import (
    RegressionConfig,
    feature_groups,
)


def build_preprocessor(for_pca=False):
    config = RegressionConfig()
    groups = feature_groups(config)
    categories = [name for name in groups["categorical"] if name != "DepositType"]

    numeric = SimpleImputer(strategy="median")
    if for_pca:
        numeric = make_pipeline(numeric, StandardScaler())
    return ColumnTransformer(
        [
            ("num", numeric, groups["numeric"]),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    sparse_output=not for_pca,
                    min_frequency=config.other_min_frequency,
                ),
                categories,
            ),
            (
                "agent",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    sparse_output=not for_pca,
                    min_frequency=config.agent_min_frequency,
                ),
                groups["agent"],
            ),
            ("flags", "passthrough", groups["flags"]),
        ],
        remainder="drop",
    )
