import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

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


# 3. Define configurations
configurations = [
    (0.95, "tied"),
    (0.80, "spherical")
]

cluster_numbers = [3, 4, 5, 6, 7, 8]

results = []


# 4. Test different numbers of clusters
for value, cov in configurations:

    pca = PCA(n_components=value, random_state=SEED)
    X_pca = pca.fit_transform(X_processed)

    for k in cluster_numbers:

        print(f"Testing PCA={value}, covariance={cov}, k={k}")

        gmm = GaussianMixture(
            n_components=k,
            covariance_type=cov,
            n_init=10,
            random_state=SEED
        )

        gmm.fit(X_pca)
        labels = gmm.predict(X_pca)

        # 5. Evaluate performance
        silhouette = silhouette_score(
            X_processed, labels,
            sample_size=5000,
            random_state=SEED
        )

        db_index = davies_bouldin_score(X_processed, labels)

        # 6. Check cluster distribution
        sizes = np.bincount(labels, minlength=k)
        percentages = (sizes / len(labels)) * 100

        # 7. Store results
        results.append({
            "PCA": value,
            "Covariance": cov,
            "Clusters": k,
            "Silhouette": silhouette,
            "Davies_Bouldin": db_index,
            "Cluster_Percentages": percentages.round(2).tolist(),
            "Converged": gmm.converged_
        })


# 8. Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Silhouette", ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv("gmm_cluster_results.csv", index=False)