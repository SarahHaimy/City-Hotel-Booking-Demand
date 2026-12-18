from src.data.loader import load_h2
from src.data.data_cleaning import clean_data
from src.clustering.k_means.features import get_feature_frame
from src.clustering.k_means.preprocessing import build_preprocessor
from src.config import SEED
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
import numpy as np


# 1. Load dataset
df = load_h2()

# 2. Clean dataset
df, report = clean_data(df, drop_zero_adr=False)

# 3. Select and engineer clustering features
X, fs = get_feature_frame(df)

# 4. Verify dataset and selected features
#print(report)
#print("Dataset shape:", X.shape)
#print("Selected features:", X.columns.tolist())
#print(X.head())

# 5. Preprocess clustering features
preprocessor = build_preprocessor(fs)
X_processed = preprocessor.fit_transform(X)

# Verify preprocessing
print("Shape before preprocessing:", X.shape)
print("Shape after preprocessing:", X_processed.shape)
#print(X_processed[:5])

# 6. Apply PCA to retain 90% of variance
pca = PCA(n_components=0.90, random_state=SEED)
X_pca = pca.fit_transform(X_processed)

print("Shape after PCA:", X_pca.shape)
print("Explained variance:", pca.explained_variance_ratio_.sum())

# 7. Train baseline GMM
gmm = GaussianMixture(
    n_components=3,
    random_state=SEED
)

gmm.fit(X_pca)

# Assign each booking to a cluster
labels = gmm.predict(X_pca)

print("Converged:", gmm.converged_)
print("Number of iterations:", gmm.n_iter_)
print("Cluster labels:", labels[:10])

# Prepare common evaluation space
eval_fs = {
    "num": [col for col in fs["num"] if col != "ADR"],
    "bin": fs["bin"],
    "cat": fs["cat"]
}

eval_preprocessor = build_preprocessor(eval_fs)
X_eval = eval_preprocessor.fit_transform(X.drop(columns=["ADR"]))


# Evaluate baseline GMM
silhouette = silhouette_score(
    X_eval, labels,
    sample_size=5000,
    random_state=SEED
)

db_index = davies_bouldin_score(X_eval, labels)

print("Silhouette Score:", silhouette)
print("Davies-Bouldin Index:", db_index)
# 9. Check cluster distribution
print("Cluster sizes:", np.bincount(labels))