"""Stage 2: Density-based novelty discovery using UMAP + HDBSCAN on confidence-gated sessions."""

from __future__ import annotations

from typing import Dict
import numpy as np
import umap
import hdbscan
from sklearn.cluster import KMeans


def run_umap_hdbscan(
    X_gated: np.ndarray,
    seed: int,
    n_neighbors: int = 15,
    min_dist: float = 0.05,
    n_components: int = 5,
    min_cluster_size: int = 15,
    min_samples: int = 5,
) -> Dict[str, np.ndarray]:
    """Run UMAP dimensionality reduction followed by HDBSCAN density clustering."""
    n = len(X_gated)
    if n < max(min_cluster_size, 10):
        return {
            "embedding": np.zeros((n, min(n_components, 2)), dtype=np.float32),
            "labels": np.full(n, -1, dtype=np.int32),
        }

    eff_neighbors = min(n_neighbors, max(2, n - 1))
    eff_components = min(n_components, max(2, n - 2))

    reducer = umap.UMAP(
        n_neighbors=eff_neighbors,
        min_dist=min_dist,
        n_components=eff_components,
        metric="euclidean",
        random_state=seed,
    )
    emb = reducer.fit_transform(X_gated)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min(min_cluster_size, max(2, n // 3)),
        min_samples=min(min_samples, max(1, n // 5)),
        metric="euclidean",
    )
    labels = clusterer.fit_predict(emb)
    return {"embedding": emb, "labels": labels}


def run_hdbscan_raw(
    X_gated: np.ndarray,
    min_cluster_size: int = 15,
    min_samples: int = 5,
) -> Dict[str, np.ndarray]:
    """Ablation: HDBSCAN directly on scaled dense features without UMAP."""
    n = len(X_gated)
    if n < max(min_cluster_size, 10):
        return {"embedding": X_gated, "labels": np.full(n, -1, dtype=np.int32)}

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min(min_cluster_size, max(2, n // 3)),
        min_samples=min(min_samples, max(1, n // 5)),
        metric="euclidean",
    )
    labels = clusterer.fit_predict(X_gated)
    return {"embedding": X_gated, "labels": labels}


def run_umap_kmeans(
    embedding: np.ndarray,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    """Ablation: K-Means on the UMAP embedding (centroid-based vs density-based)."""
    n = len(embedding)
    if n < 2 or n_clusters < 2:
        return np.zeros(n, dtype=np.int32)
    k = min(n_clusters, n)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    return km.fit_predict(embedding)
