from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
import numpy as np

def build_preprocessor(fs: dict) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("log",   FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    transformers = [
        ("num", num_pipe, fs["num"]),
        ("bin", "passthrough", fs["bin"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", 
         min_frequency=0.01, sparse_output=False), fs["cat"]),
    ]
    return ColumnTransformer(transformers)

