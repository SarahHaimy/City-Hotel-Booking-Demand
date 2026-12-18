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

# 3. Apply PCA
pca = PCA(n_components=0.90, random_state=SEED)
X_pca = pca.fit_transform(X_processed)

# 4. Define hyperparameter search space
cluster_numbers = [2, 3, 4, 5, 6, 7, 8]
covariance_types = ["full", "tied", "diag", "spherical"]

results = []

# 5. Train GMM with different hyperparameters
for k in cluster_numbers:
    for cov in covariance_types:

        gmm = GaussianMixture(
            n_components=k,
            covariance_type=cov,
            random_state=SEED
        )

        gmm.fit(X_pca)
        labels = gmm.predict(X_pca)

        # Evaluate clustering performance
        silhouette = silhouette_score(
            X_pca, labels, sample_size=5000, random_state=SEED
        )

        db_index = davies_bouldin_score(X_pca, labels)

        bic = gmm.bic(X_pca)
        aic = gmm.aic(X_pca)    

        # Store experiment results
        results.append({
            "n_components": k,
            "covariance_type": cov,
            "silhouette": silhouette,
            "davies_bouldin": db_index,
            "BIC": bic,
            "AIC": aic,
            "converged": gmm.converged_
        })

# Convert results into a table
results_df = pd.DataFrame(results)

# Sort by highest silhouette score
results_df = results_df.sort_values(
    by="silhouette", ascending=False
)

print(results_df.to_string(index=False))        
# Save tuning results
results_df.to_csv("gmm_tuning_results.csv", index=False)