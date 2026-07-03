import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage


def plot_pca_clusters(X, labels_dict, y_true, class_names, out_path):
    pca = PCA(n_components=2, random_state=0)
    X_2d = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_

    n_plots = len(labels_dict) + 1
    fig, axes = plt.subplots(1, n_plots, figsize=(5.5 * n_plots, 5))

    ax = axes[0]
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_true, cmap="tab10", s=18, alpha=0.8)
    ax.set_title("Classe estelar real (referencia)")
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% var.)")
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}% var.)")
    handles, _ = scatter.legend_elements()
    ax.legend(handles, class_names, fontsize=7, loc="best")

    for i, (name, labels) in enumerate(labels_dict.items(), start=1):
        ax = axes[i]
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="tab10", s=18, alpha=0.8)
        ax.set_title(f"Clusters: {name}")
        ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% var.)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return var_exp


def plot_k_selection(k_values, silhouette_by_algo, out_path):
    plt.figure(figsize=(7, 5))
    for algo_name, scores in silhouette_by_algo.items():
        plt.plot(k_values, scores, marker="o", label=algo_name)
    plt.xlabel("Numero de clusters (k)")
    plt.ylabel("Silhouette Score (medio)")
    plt.title("Selecao do numero de clusters via indice de Silhouette")
    plt.axvline(6, color="gray", linestyle="--", alpha=0.6,
                label="k=6 (nº real de classes)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_dendrogram(X, out_path, max_display=40):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(max_display, len(X)), replace=False)
    Z = linkage(X[idx], method="ward")

    plt.figure(figsize=(10, 5))
    dendrogram(Z)
    plt.title("Dendrograma - Clustering Hierarquico (amostra de estrelas)")
    plt.xlabel("Indice da amostra")
    plt.ylabel("Distancia (Ward)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_metric_comparison(df_summary, out_path):
    metrics = ["silhouette", "davies_bouldin", "calinski_harabasz", "ARI", "NMI"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, metric in zip(axes, metrics):
        means = df_summary[f"{metric}_mean"]
        stds = df_summary[f"{metric}_std"]
        ax.bar(df_summary["algoritmo"], means, yerr=stds, capsize=4,
               color=["#4C72B0", "#DD8452", "#55A868"])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
