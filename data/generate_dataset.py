import numpy as np
import pandas as pd

RANDOM_SEED = 42
T_SOL = 5778.0     # temperatura efetiva do Sol (K)
M_SOL = 4.83       # magnitude absoluta do Sol

STELLAR_CLASSES = {
    0: {"name": "Ana Marrom (Brown Dwarf)",     "T": (1300, 2400),  "R": (0.09, 0.5)},
    1: {"name": "Ana Vermelha (Red Dwarf)",      "T": (2400, 4000),  "R": (0.10, 0.60)},
    2: {"name": "Ana Branca (White Dwarf)",      "T": (8000, 40000), "R": (0.008, 0.02)},
    3: {"name": "Sequencia Principal",            "T": (4000, 30000), "R": (0.5, 10.0)},
    4: {"name": "Supergigante",                    "T": (3000, 25000), "R": (30.0, 500.0)},
    5: {"name": "Hipergigante",                    "T": (3000, 35000), "R": (500.0, 2000.0)},
}

def wien_color(temp_k):
    peak_nm = 2.8977719e6 / temp_k  # lei do deslocamento de Wien (nm)
    if peak_nm < 150:
        return "Azul"
    elif peak_nm < 300:
        return "Azul-Branco"
    elif peak_nm < 450:
        return "Branco"
    elif peak_nm < 650:
        return "Amarelo-Branco"
    elif peak_nm < 900:
        return "Amarelo"
    elif peak_nm < 1200:
        return "Laranja"
    else:
        return "Vermelho"


def generate_dataset(n_per_class=80, missing_frac=0.02, outlier_frac=0.01,
                      seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for label, info in STELLAR_CLASSES.items():
        t_lo, t_hi = info["T"]
        r_lo, r_hi = info["R"]
        for _ in range(n_per_class):
            temp = np.exp(rng.uniform(np.log(t_lo), np.log(t_hi)))
            radius = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi)))

            temp *= rng.normal(1.0, 0.03)
            radius *= rng.normal(1.0, 0.03)
            temp = max(temp, 500.0)
            radius = max(radius, 0.001)

            luminosity = (radius ** 2) * ((temp / T_SOL) ** 4)
            luminosity *= rng.normal(1.0, 0.05)
            luminosity = max(luminosity, 1e-6)

            abs_mag = M_SOL - 2.5 * np.log10(luminosity)
            color = wien_color(temp)

            rows.append({
                "temperatura_K": temp,
                "luminosidade_Lsol": luminosity,
                "raio_Rsol": radius,
                "magnitude_absoluta": abs_mag,
                "cor": color,
                "classe_estelar": label,
                "classe_nome": info["name"],
            })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n_missing = int(missing_frac * len(df))
    miss_idx = rng.choice(df.index, size=n_missing, replace=False)
    miss_cols = rng.choice(["temperatura_K", "raio_Rsol", "luminosidade_Lsol"],
                            size=n_missing)
    for idx, col in zip(miss_idx, miss_cols):
        df.loc[idx, col] = np.nan

    n_out = int(outlier_frac * len(df))
    out_idx = rng.choice(df.index, size=n_out, replace=False)
    for idx in out_idx:
        col = rng.choice(["temperatura_K", "raio_Rsol"])
        if pd.notna(df.loc[idx, col]):
            df.loc[idx, col] *= rng.choice([5.0, 0.1])

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "/home/claude/astro_clustering/data/stellar_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Dataset gerado com {len(df)} amostras -> {out_path}")
    print(df.head())
    print("\nContagem por classe:")
    print(df["classe_nome"].value_counts())
