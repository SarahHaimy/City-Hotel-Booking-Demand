import numpy as np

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


# 2. Extract original clustering features
X, fs = get_feature_frame(df)


# 3. Select tuned features
tuned_fs = {
    "num": [
        "LeadTime",
        "TotalNights",
        "TotalGuests",
        "TotalOfSpecialRequests"
    ],
    "bin": [
        "HasChildren",
        "HasParking",
        "IsRepeatedGuest"
    ],
    "cat": []
}

X_tuned = X[tuned_fs["num"] + tuned_fs["bin"]]


# 4. Preprocess selected features
preprocessor = build_preprocessor(tuned_fs)
X_processed = preprocessor.fit_transform(X_tuned)


# 5. Apply PCA
pca = PCA(n_components=0.90, random_state=SEED)
X_pca = pca.fit_transform(X_processed)

print("Selected features:", X_tuned.shape)
print("Shape after PCA:", X_pca.shape)
print("Explained variance:", pca.explained_variance_ratio_.sum())


# 6. Train tuned GMM
gmm = GaussianMixture(
    n_components=2,
    covariance_type="spherical",
    n_init=10,
    random_state=SEED
)

gmm.fit(X_pca)
labels = gmm.predict(X_pca)

print("Converged:", gmm.converged_)
print("Number of iterations:", gmm.n_iter_)


# 7. Prepare common evaluation space
eval_fs = {
    "num": [col for col in fs["num"] if col != "ADR"],
    "bin": fs["bin"],
    "cat": fs["cat"]
}

eval_preprocessor = build_preprocessor(eval_fs)
X_eval = eval_preprocessor.fit_transform(X.drop(columns=["ADR"]))


# 8. Evaluate tuned GMM
silhouette = silhouette_score(
    X_eval, labels,
    sample_size=5000,
    random_state=SEED
)

db_index = davies_bouldin_score(X_eval, labels)

print("Silhouette Score:", silhouette)
print("Davies-Bouldin Index:", db_index)


# 9. Check cluster distribution
sizes = np.bincount(labels)
percentages = (sizes / len(labels)) * 100

print("Cluster sizes:", sizes)
print("Cluster percentages:", percentages.round(2))