# plot_spotify_clusters.py
# Visualize K-Means clusters exported from C++ using Matplotlib only (no Seaborn)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --- Step 1: Load the exported CSV from C++ ---
# csv_path = "../data/spotify_features_and_labels.csv"  # adjust if needed
df = pd.read_csv("../data/spotify_features_and_labels.csv")

if "Cluster" not in df.columns:
    raise ValueError(
        "CSV must contain a 'Cluster' column exported by your C++ code.")

# --- Step 2: Separate features and cluster labels ---
features = [col for col in df.columns if col != "Cluster"]
X = df[features].values
y = df["Cluster"].values

# --- Step 3: Standardize the feature data ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Step 4: Reduce dimensions using PCA for visualization ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# --- Step 5: Plot using Matplotlib ---
plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    s=15,
    alpha=0.8
)

plt.title("Spotify Song Clusters (K-Means, PCA Projection)", fontsize=14)
plt.xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")

# Add colorbar to show cluster IDs
cbar = plt.colorbar(scatter)
cbar.set_label("Cluster ID")

plt.tight_layout()
plt.savefig("../plots/spotify_clusters_pca.png", dpi=300)
plt.show()

print("✅ Visualization complete! Saved plot as 'plots/spotify_clusters_pca.png'")
