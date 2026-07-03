import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

NUMERIC_COLS = ["temperatura_K", "luminosidade_Lsol", "raio_Rsol", "magnitude_absoluta"]
LOG_COLS = ["temperatura_K", "luminosidade_Lsol", "raio_Rsol"]


def exploratory_report(df: pd.DataFrame) -> dict:
    report = {
        "n_amostras": len(df),
        "n_atributos": df.shape[1],
        "faltantes_por_coluna": df.isna().sum().to_dict(),
        "estatisticas": df[NUMERIC_COLS].describe().to_dict(),
        "classes_balanceadas": df["classe_nome"].value_counts().to_dict(),
    }
    return report


def _iqr_clip(series: pd.Series) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 3 * iqr, q3 + 3 * iqr
    return series.clip(lower=low, upper=high)


def preprocess(df: pd.DataFrame):
    df = df.copy()

    for col in NUMERIC_COLS:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in NUMERIC_COLS:
        df[col] = _iqr_clip(df[col])

    for col in LOG_COLS:
        df[f"log_{col}"] = np.log10(df[col].clip(lower=1e-6))

    le = LabelEncoder()
    df["cor_encoded"] = le.fit_transform(df["cor"])

    feature_cols = ["log_temperatura_K", "log_luminosidade_Lsol",
                     "log_raio_Rsol", "magnitude_absoluta"]

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    y_true = df["classe_estelar"].values

    return df, X, y_true, feature_cols, scaler


if __name__ == "__main__":
    df = pd.read_csv("/home/claude/astro_clustering/data/stellar_dataset.csv")
    report = exploratory_report(df)
    print("Amostras:", report["n_amostras"])
    print("Faltantes por coluna:", report["faltantes_por_coluna"])
    print("Distribuicao de classes:", report["classes_balanceadas"])

    df_proc, X, y_true, feature_cols, scaler = preprocess(df)
    print("\nFeatures usadas no clustering:", feature_cols)
    print("Shape da matriz X:", X.shape)
    print("Media apos padronizacao (~0):", X.mean(axis=0).round(3))
    print("Desvio-padrao apos padronizacao (~1):", X.std(axis=0).round(3))
