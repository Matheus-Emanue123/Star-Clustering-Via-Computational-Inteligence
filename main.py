import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import preprocess, exploratory_report
from clustering import run_kmeans, fuzzy_c_means, run_hierarchical
from evaluation import evaluate_clustering
from visualize import (plot_pca_clusters, plot_k_selection, plot_dendrogram,
                        plot_metric_comparison)

from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "stellar_dataset.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_RUNS_STOCHASTIC = 30
K_RANGE = range(2, 9)
K_FINAL = 6


def step1_load_and_preprocess():
    print("=" * 70)
    print("ETAPA 1: Carregamento e pre-processamento dos dados")
    print("=" * 70)
    df = pd.read_csv(DATA_PATH)
    report = exploratory_report(df)
    print(f"Amostras: {report['n_amostras']} | Atributos originais: {report['n_atributos']}")
    print(f"Valores faltantes por coluna: {report['faltantes_por_coluna']}")
    print(f"Distribuicao de classes (balanceamento): {report['classes_balanceadas']}")

    df_proc, X, y_true, feature_cols, scaler = preprocess(df)
    print(f"\nAtributos usados no clustering (apos transformacao log + padronizacao): {feature_cols}")
    class_names = (df_proc.sort_values("classe_estelar")["classe_nome"]
                   .drop_duplicates().tolist())
    return df_proc, X, y_true, feature_cols, class_names


def step2_split(X, y_true):
    print("\n" + "=" * 70)
    print("ETAPA 2: Divisao treino (80%) / teste (20%), estratificada")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_true, test_size=0.2, random_state=42, stratify=y_true)
    print(f"Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")
    return X_train, X_test, y_train, y_test


def step3_k_selection(X_train):
    print("\n" + "=" * 70)
    print("ETAPA 3: Selecao do numero de clusters (k) via indice de Silhouette")
    print("=" * 70)
    silhouette_by_algo = {"K-Means": [], "Fuzzy C-Means": [], "Hierarquico (Ward)": []}
    rows = []
    for k in K_RANGE:
        labels_km, _ = run_kmeans(X_train, k, random_state=0)
        labels_fcm, _ = fuzzy_c_means(X_train, k, random_state=0)
        labels_hc, _ = run_hierarchical(X_train, k)

        for name, labels in [("K-Means", labels_km), ("Fuzzy C-Means", labels_fcm),
                              ("Hierarquico (Ward)", labels_hc)]:
            m = evaluate_clustering(X_train, labels)
            silhouette_by_algo[name].append(m["silhouette"])
            rows.append({"k": k, "algoritmo": name, **m})

    df_k = pd.DataFrame(rows)
    df_k.to_csv(os.path.join(RESULTS_DIR, "selecao_k.csv"), index=False)
    plot_k_selection(list(K_RANGE), silhouette_by_algo,
                      os.path.join(RESULTS_DIR, "selecao_k_silhouette.png"))
    print(f"Resultados salvos em results/selecao_k.csv e results/selecao_k_silhouette.png")
    print(f"-> k escolhido para os experimentos finais: k={K_FINAL} "
          f"(coincide com o numero real de classes fisicas simuladas)")
    return df_k


def step4_final_experiments(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 70)
    print(f"ETAPA 4: Experimentos finais com k={K_FINAL} "
          f"({N_RUNS_STOCHASTIC} execucoes p/ algoritmos estocasticos)")
    print("=" * 70)

    all_runs = []
    final_labels_train = {}

    for run in range(N_RUNS_STOCHASTIC):
        labels_tr, info = run_kmeans(X_train, K_FINAL, random_state=run)
        m_tr = evaluate_clustering(X_train, labels_tr, y_train)
        from sklearn.metrics import pairwise_distances_argmin
        labels_te = pairwise_distances_argmin(X_test, info["centroids"])
        m_te = evaluate_clustering(X_test, labels_te, y_test)
        all_runs.append({"algoritmo": "K-Means", "run": run, "conjunto": "treino", **m_tr})
        all_runs.append({"algoritmo": "K-Means", "run": run, "conjunto": "teste", **m_te})
    final_labels_train["K-Means"] = labels_tr

    for run in range(N_RUNS_STOCHASTIC):
        labels_tr, info = fuzzy_c_means(X_train, K_FINAL, random_state=run)
        m_tr = evaluate_clustering(X_train, labels_tr, y_train)
        dist_te = np.linalg.norm(X_test[:, None, :] - info["centroids"][None, :, :], axis=2)
        labels_te = np.argmin(dist_te, axis=1)
        m_te = evaluate_clustering(X_test, labels_te, y_test)
        all_runs.append({"algoritmo": "Fuzzy C-Means", "run": run, "conjunto": "treino", **m_tr})
        all_runs.append({"algoritmo": "Fuzzy C-Means", "run": run, "conjunto": "teste", **m_te})
    final_labels_train["Fuzzy C-Means"] = labels_tr

    labels_tr, _ = run_hierarchical(X_train, K_FINAL)
    m_tr = evaluate_clustering(X_train, labels_tr, y_train)
    labels_te, _ = run_hierarchical(X_test, K_FINAL)
    m_te = evaluate_clustering(X_test, labels_te, y_test)
    all_runs.append({"algoritmo": "Hierarquico (Ward)", "run": 0, "conjunto": "treino", **m_tr})
    all_runs.append({"algoritmo": "Hierarquico (Ward)", "run": 0, "conjunto": "teste", **m_te})
    final_labels_train["Hierarquico (Ward)"] = labels_tr

    df_runs = pd.DataFrame(all_runs)
    df_runs.to_csv(os.path.join(RESULTS_DIR, "execucoes_individuais.csv"), index=False)

    metric_cols = ["silhouette", "davies_bouldin", "calinski_harabasz", "ARI", "NMI"]
    summary = (df_runs.groupby(["algoritmo", "conjunto"])[metric_cols]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "resumo_final.csv"), index=False)

    print("\nResumo final (media +/- desvio padrao):")
    print(summary.to_string(index=False))

    summary_test = summary[summary["conjunto"] == "teste"].reset_index(drop=True)
    plot_metric_comparison(summary_test, os.path.join(RESULTS_DIR, "comparacao_metricas_teste.png"))

    return df_runs, summary, final_labels_train


def step5_visualizations(X_train, y_train, class_names, final_labels_train):
    print("\n" + "=" * 70)
    print("ETAPA 5: Visualizacoes (PCA 2D e dendrograma)")
    print("=" * 70)
    plot_pca_clusters(X_train, final_labels_train, y_train, class_names,
                       os.path.join(RESULTS_DIR, "pca_clusters_comparacao.png"))
    plot_dendrogram(X_train, os.path.join(RESULTS_DIR, "dendrograma.png"))
    print("Graficos salvos em results/pca_clusters_comparacao.png e results/dendrograma.png")


def main():
    df_proc, X, y_true, feature_cols, class_names = step1_load_and_preprocess()
    X_train, X_test, y_train, y_test = step2_split(X, y_true)
    step3_k_selection(X_train)
    df_runs, summary, final_labels_train = step4_final_experiments(
        X_train, X_test, y_train, y_test)
    step5_visualizations(X_train, y_train, class_names, final_labels_train)

    print("\n" + "=" * 70)
    print("CONCLUIDO. Todos os resultados foram salvos em: results/")
    print("=" * 70)


if __name__ == "__main__":
    main()
