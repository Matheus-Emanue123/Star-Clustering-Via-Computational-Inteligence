import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering


def run_kmeans(X, n_clusters, random_state=0, n_init=10):
    model = KMeans(n_clusters=n_clusters, random_state=random_state,
                    n_init=n_init)
    labels = model.fit_predict(X)
    return labels, {"centroids": model.cluster_centers_, "inertia": model.inertia_}


def fuzzy_c_means(X, n_clusters, m=2.0, max_iter=150, tol=1e-5,
                   random_state=0):
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape

    U = rng.random((n_samples, n_clusters))
    U = U / U.sum(axis=1, keepdims=True)

    for _ in range(max_iter):
        U_old = U.copy()
        Um = U ** m

        centroids = (Um.T @ X) / (Um.sum(axis=0)[:, None] + 1e-12)

        dist = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        dist = np.fmax(dist, 1e-10)

        power = 2.0 / (m - 1.0)
        inv_dist = dist ** (-power)
        U = inv_dist / inv_dist.sum(axis=1, keepdims=True)

        if np.linalg.norm(U - U_old) < tol:
            break

    labels = np.argmax(U, axis=1)
    return labels, {"membership": U, "centroids": centroids}


def run_hierarchical(X, n_clusters, linkage="ward"):
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X)
    return labels, {"linkage": linkage}


ALGORITHMS = {
    "K-Means": run_kmeans,
    "Fuzzy C-Means": fuzzy_c_means,
    "Hierarquico (Ward)": run_hierarchical,
}
