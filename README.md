# Agrupamento de Estrelas via Técnicas de Inteligência Computacional

**CEFET-MG — Inteligência Computacional — 01/2026 — Prof. Alisson Marques da Silva**

## Tema

Agrupamento (clustering) de estrelas com base em propriedades físicas
(temperatura efetiva, luminosidade, raio e magnitude absoluta), simulando um
**Diagrama Hertzsprung-Russell (HR)**. O objetivo é verificar se técnicas de
agrupamento não supervisionado conseguem redescobrir, a partir apenas das
variáveis físicas, as classes estelares clássicas (Anã Marrom, Anã Vermelha,
Anã Branca, Sequência Principal, Supergigante e Hipergigante).

## Dados

O dataset é **simulado, porém fisicamente realista**: cada estrela é
amostrada dentro de faixas reais de temperatura e raio (literatura de
astrofísica estelar) para cada uma das 6 classes, e a luminosidade é
**derivada pela Lei de Stefan-Boltzmann** (`L/L☉ = (R/R☉)² · (T/T☉)⁴`), com
ruído instrumental adicionado. Ver `data/generate_dataset.py` para todas as
faixas e referências usadas. O uso de dados simulados é explicitamente
permitido pelo enunciado do trabalho.

- 480 amostras (80 por classe, balanceado)
- 4 atributos numéricos usados no clustering: temperatura, luminosidade,
  raio, magnitude absoluta (mais 1 atributo categórico — cor — não usado no
  clustering principal)
- Valores faltantes e outliers foram injetados propositalmente para exigir
  tratamento no pré-processamento (imputação e *clipping* por IQR)

## Algoritmos avaliados

1. **K-Means** (`sklearn.cluster.KMeans`)
2. **Fuzzy C-Means** — implementação própria (algoritmo de Bezdek, 1981) em
   `src/clustering.py`, pois a biblioteca `scikit-fuzzy` não está disponível
   no ambiente
3. **Clustering Hierárquico Aglomerativo** (linkage = Ward)

## Estrutura do projeto

```
astro_clustering/
├── data/
│   ├── generate_dataset.py      # gera o dataset simulado
│   └── stellar_dataset.csv      # dataset gerado (480 amostras)
├── src/
│   ├── preprocessing.py         # limpeza, transformação log, padronização
│   ├── clustering.py            # K-Means, Fuzzy C-Means, Hierárquico
│   ├── evaluation.py            # métricas internas e externas
│   └── visualize.py             # PCA 2D, dendrograma, gráficos comparativos
├── results/                     # gerado ao rodar main.py (tabelas + gráficos)
├── main.py                      # orquestra todo o pipeline experimental
└── README.md
```

## Metodologia experimental

1. Divisão treino (80%) / teste (20%), estratificada pela classe real.
2. Seleção do número de clusters *k* (2 a 8) via índice de Silhouette no
   conjunto de treino (`results/selecao_k.csv` e `.png`).
3. Experimentos finais com **k = 6** (número real de classes simuladas):
   - K-Means e Fuzzy C-Means (estocásticos) são executados **30 vezes** com
     sementes diferentes → média ± desvio-padrão.
   - Hierárquico é determinístico → 1 execução.
   - Todas as métricas são calculadas em treino **e** teste.
4. Métricas: Silhouette, Davies-Bouldin, Calinski-Harabasz (internas) e
   Adjusted Rand Index / Normalized Mutual Information (externas, comparando
   com a classe física real — disponível apenas por o dataset ser simulado).

## Como executar

Requisitos: Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `scipy`,
`matplotlib`.

```bash
pip install numpy pandas scikit-learn scipy matplotlib

# 1) gerar o dataset (já vem gerado, mas pode ser regenerado)
python data/generate_dataset.py

# 2) rodar todo o pipeline de experimentos
python main.py
```

Todos os resultados (tabelas `.csv` e gráficos `.png`) são salvos em
`results/`.

## Arquivos de resultado gerados

| Arquivo | Conteúdo |
|---|---|
| `selecao_k.csv` / `selecao_k_silhouette.png` | métricas internas para k=2..8 |
| `execucoes_individuais.csv` | todas as 30+30+1 execuções individuais |
| `resumo_final.csv` | média ± desvio-padrão por algoritmo/conjunto |
| `comparacao_metricas_teste.png` | gráfico de barras comparando os 3 algoritmos |
| `pca_clusters_comparacao.png` | clusters encontrados vs. classe real (PCA 2D) |
| `dendrograma.png` | dendrograma do clustering hierárquico |

## Observação sobre reprodutibilidade

Todas as sementes aleatórias são fixadas (`random_state`/`seed`), então a
geração do dataset e os experimentos são 100% reprodutíveis.

## O que falta para o trabalho completo

Este repositório cobre a **parte de implementação** (dados, pré-processamento,
algoritmos, experimentos, métricas e resultados). Ainda restam, para o artigo
final: revisão da literatura, redação (introdução, metodologia, discussão,
conclusão), formatação em template de artigo científico (≤6 páginas) e a
apresentação de slides — a serem feitos pelo grupo com base nos resultados
gerados aqui.
