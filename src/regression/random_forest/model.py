"""Random Forest pipelines for the CLI and application."""

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import SEED
from src.regression.linear_regression.features import RAW_INPUT_COLUMNS, engineer_features
from src.regression.random_forest.preprocessing import build_preprocessor

REQUIRED_INPUTS = [column for column in RAW_INPUT_COLUMNS if column != "DepositType"]
BASELINE_PARAMS = {"n_estimators": 100, "max_features": 1.0, "min_samples_leaf": 1, "max_depth": 0}
TUNED_PARAMS = {**BASELINE_PARAMS, "n_estimators": 200, "max_features": 0.7}


def engineer_booking_features(bookings):
    # The shared engineer expects this column. Replace it with a constant so
    # prediction callers never need to supply deposit information.
    return engineer_features(bookings.assign(DepositType="null"))


def build_pipeline(params, feature_space="original", n_components=None):
    if feature_space not in {"original", "pca"}:
        raise ValueError("Random Forest regression supports original features and PCA.")
    use_pca = feature_space == "pca"
    options = {**BASELINE_PARAMS, **params}
    options["max_depth"] = options["max_depth"] or None
    steps = [
        ("features", FunctionTransformer(engineer_booking_features, validate=False)),
        ("preprocess", build_preprocessor(for_pca=use_pca)),
    ]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.90 if n_components is None else n_components, random_state=SEED)))
    steps.append(("forest", RandomForestRegressor(**options, random_state=SEED, n_jobs=-1)))
    return Pipeline(steps)

