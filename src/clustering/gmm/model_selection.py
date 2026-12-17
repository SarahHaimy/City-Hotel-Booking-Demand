import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from src.data.loader import load_h2
from src.data.data_cleaning import clean_data
from src.clustering.k_means.features import get_feature_frame
from src.clustering.k_means.preprocessing import build_preprocessor
from src.config import SEED


# 1. Load and clean dataset
df = load_h2()
df, report = clean_data(df, drop_zero_adr=False)


# 2. Select and preprocess features
X, fs = get_feature_frame(df)

preprocessor = build_preprocessor(fs)
X_processed = preprocessor.fit_transform(X)


# 3. Apply PCA
pca = PCA(n_components=0.90, random_state=SEED)
X_pca = pca.fit_transform(X_processed)


# 4. Compare shortlisted GMM configurations
for cov in ["spherical", "tied"]:

    gmm = GaussianMixture(
        n_components=2,
        covariance_type=cov,
        random_state=SEED
    )

    gmm.fit(X_pca)
    labels = gmm.predict(X_pca)

    print("\nCovariance type:", cov)
    print("Converged:", gmm.converged_)

    # 5. Check cluster distribution
    sizes = np.bincount(labels, minlength=2)
    percentages = (sizes / len(labels)) * 100

    print("Cluster sizes:", sizes)
    print("Cluster percentages:", percentages.round(2))

    # 6. Analyze customer characteristics
    cluster_data = X.copy()
    cluster_data["Cluster"] = labels

    profile = cluster_data.groupby("Cluster").mean(
        numeric_only=True
    )

    print("\nCluster profiles:")
    print(profile.T.round(2))

    # 7. Most common categorical values
    for col in fs["cat"]:
        common_values = cluster_data.groupby("Cluster")[col].agg(
            lambda x: x.mode().iloc[0]
        )

        print(f"\nMost common {col}:")
        print(common_values)