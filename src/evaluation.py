import numpy as np
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
)


def evaluate_clustering(X, labels, y_true=None):
    metrics = {}
    n_found = len(set(labels))

    if n_found > 1 and n_found < len(X):
        metrics["silhouette"] = silhouette_score(X, labels)
        metrics["davies_bouldin"] = davies_bouldin_score(X, labels)
        metrics["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    else:
        metrics["silhouette"] = np.nan
        metrics["davies_bouldin"] = np.nan
        metrics["calinski_harabasz"] = np.nan

    if y_true is not None:
        metrics["ARI"] = adjusted_rand_score(y_true, labels)
        metrics["NMI"] = normalized_mutual_info_score(y_true, labels)

    metrics["n_clusters_encontrados"] = n_found
    return metrics
