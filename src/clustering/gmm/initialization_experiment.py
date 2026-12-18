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


# 2. Select features and exclude ADR from clustering
X, fs = get_feature_frame(df)

X_no_adr = X.drop(columns=["ADR"])

fs_no_adr = {
    "num": [col for col in fs["num"] if col != "ADR"],
    "bin": fs["bin"],
    "cat": fs["cat"]
}

# Preprocess remaining features
preprocessor = build_preprocessor(fs_no_adr)
X_processed = preprocessor.fit_transform(X_no_adr)


# 3. Define configurations
configurations = [
    (0.95, "tied"),
    (0.80, "spherical")
]

n_init_values = [1, 5, 10]

results = []


# 4. Apply PCA and test different initializations
for value, cov in configurations:

    pca = PCA(n_components=value, random_state=SEED)
    X_pca = pca.fit_transform(X_processed)

    for n in n_init_values:

        print(f"Testing PCA={value}, covariance={cov}, n_init={n}")

        gmm = GaussianMixture(
            n_components=2,
            covariance_type=cov,
            n_init=n,
            random_state=SEED
        )

        gmm.fit(X_pca)
        labels = gmm.predict(X_pca)

        if n == 10:
            cluster_data = X.copy()
            cluster_data["Cluster"] = labels

            print("\nCluster sizes:")
            print(cluster_data["Cluster"].value_counts())

            print("\nCluster profiles:")
            print(cluster_data.groupby("Cluster").mean(
                numeric_only=True
            ).T.round(2))

            print("\nZero ADR percentage:")
            print((cluster_data["ADR"] == 0).groupby(
                labels
            ).mean() * 100)

        # 5. Evaluate performance
        silhouette = silhouette_score(
            X_processed, labels,
            sample_size=5000,
            random_state=SEED
        )

        db_index = davies_bouldin_score(X_processed, labels)

        # 6. Store results
        results.append({
            "PCA": value,
            "Covariance": cov,
            "n_init": n,
            "Silhouette": silhouette,
            "Davies_Bouldin": db_index,
            "Converged": gmm.converged_
        })

        


# 7. Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Silhouette", ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv("gmm_initialization_results.csv", index=False)