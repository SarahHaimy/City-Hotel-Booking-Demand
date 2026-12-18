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


# 3. Define PCA settings and covariance types
pca_values = [0.80, 0.90, 0.95, None]
covariance_types = ["tied", "spherical"]

results = []


# 4. Experiment with different PCA settings
for value in pca_values:

    if value is None:
        X_model = X_processed
        pca_name = "No PCA"
    else:
        pca = PCA(n_components=value, random_state=SEED)
        X_model = pca.fit_transform(X_processed)
        pca_name = f"{int(value * 100)}%"

    # 5. Train both GMM configurations
    for cov in covariance_types:

        print(f"Testing PCA: {pca_name}, Covariance: {cov}")

        gmm = GaussianMixture(
            n_components=2,
            covariance_type=cov,
            random_state=SEED
        )

        gmm.fit(X_model)
        labels = gmm.predict(X_model)

        # 6. Evaluate using the same feature space
        silhouette = silhouette_score(
            X_processed,
            labels,
            sample_size=5000,
            random_state=SEED
        )

        db_index = davies_bouldin_score(X_processed, labels)

        # 7. Check cluster distribution
        sizes = np.bincount(labels, minlength=2)

        # 8. Store results
        results.append({
            "PCA": pca_name,
            "Dimensions": X_model.shape[1],
            "Covariance": cov,
            "Silhouette": silhouette,
            "Davies_Bouldin": db_index,
            "Cluster_0": sizes[0],
            "Cluster_1": sizes[1],
            "Converged": gmm.converged_
        })


# 9. Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Silhouette", ascending=False
)

print("\nPCA Experiment Results:")
print(results_df.to_string(index=False))


# 10. Save results
results_df.to_csv("gmm_pca_results.csv", index=False)