"""
Пример 2: кластеризация городов по блюдам.
Город = вектор частотности блюд, дальше k-means / иерархия / спектральная.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

DATA_PATH = Path("data/city_dishes.json")
OUTPUT_DIR = Path("output")


def load_matrix(path=DATA_PATH):
    """Матрица город × блюдо из нормализованных частот."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cities = data["cities"]
    dishes = data["dishes"]
    X = np.array([[data["norm_freq"][c][d] for d in dishes] for c in cities], dtype=float)
    X = normalize(X)  # L2, как в лекции
    return cities, dishes, X, data


def elbow_and_silhouette(X, k_min=2, k_max=6, out_prefix=None):
    """Метод локтя и silhouette, чтобы выбрать k."""
    ks = list(range(k_min, min(k_max, len(X)) + 1))
    inertias = []
    sils = []
    for k in ks:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        inertias.append(
            KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_
        )
        sils.append(silhouette_score(X, labels))

    best_k = ks[int(np.argmax(sils))]
    print("silhouette по k:", list(zip(ks, [round(s, 3) for s in sils])))
    print(f"по silhouette лучше взять k={best_k}")

    if out_prefix:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(ks, inertias, marker="o")
        axes[0].set_title("Метод локтя (inertia)")
        axes[0].set_xlabel("k")
        axes[0].set_ylabel("inertia")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(ks, sils, marker="o", color="green")
        axes[1].axvline(best_k, color="red", linestyle="--")
        axes[1].set_title("Silhouette score")
        axes[1].set_xlabel("k")
        axes[1].set_ylabel("silhouette")
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{out_prefix}_k_choice.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    return best_k


def cluster_all(X, k):
    """Три метода из задания."""
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
    hier = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    spec = SpectralClustering(
        n_clusters=k, affinity="cosine", random_state=42, assign_labels="kmeans"
    ).fit_predict(X)
    return km, hier, spec


def top_dishes_by_cluster(cities, dishes, X, labels, top_n=5):
    """Средний профиль кластера → топ блюд."""
    result = {}
    for cl in sorted(set(labels)):
        idx = np.where(labels == cl)[0]
        mean_vec = X[idx].mean(axis=0)
        order = mean_vec.argsort()[::-1][:top_n]
        result[int(cl)] = {
            "cities": [cities[i] for i in idx],
            "top_dishes": [
                {"dish": dishes[j], "score": float(mean_vec[j])} for j in order
            ],
        }
    return result


def plot_clusters(cities, X, labels, title, out_path):
    """PCA в 2D, чтобы глазами посмотреть кластеры."""
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_colors=len(set(labels)))
    for cl in sorted(set(labels)):
        idx = np.where(labels == cl)[0]
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=120,
            color=palette[cl],
            label=f"кластер {cl}",
        )
        for i in idx:
            ax.annotate(cities[i], (coords[i, 0], coords[i, 1]), fontsize=9)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(cities, dishes, X, out_path):
    """Тепловая карта частотности блюд."""
    # берем не все блюда — иначе мелко
    df = pd.DataFrame(X, index=cities, columns=dishes)
    # оставляем блюда с наибольшей дисперсией
    keep = df.var().sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(df[keep], cmap="YlOrRd", ax=ax)
    ax.set_title("Частотность блюд по городам (норм.)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Кластеризация городов по блюдам")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--k", default="auto", help="число кластеров или auto")
    parser.add_argument("--output", default="city_clusters")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_prefix = args.output
    if not Path(out_prefix).parent.name and "/" not in out_prefix:
        out_prefix = str(OUTPUT_DIR / out_prefix)

    cities, dishes, X, raw = load_matrix(args.data)
    print(f"городов={len(cities)}, блюд={len(dishes)}")

    if args.k == "auto":
        k = elbow_and_silhouette(X, out_prefix=out_prefix)
    else:
        k = int(args.k)
        elbow_and_silhouette(X, out_prefix=out_prefix)

    km, hier, spec = cluster_all(X, k)
    df = pd.DataFrame(
        {
            "city": cities,
            "kmeans": km,
            "hier": hier,
            "spectral": spec,
        }
    )
    df.to_csv(f"{out_prefix}_labels.csv", index=False)
    print(df.to_string(index=False))

    plot_heatmap(cities, dishes, X, f"{out_prefix}_heatmap.png")
    plot_clusters(cities, X, km, f"KMeans (k={k})", f"{out_prefix}_kmeans.png")
    plot_clusters(cities, X, hier, f"Hierarchical (k={k})", f"{out_prefix}_hier.png")
    plot_clusters(cities, X, spec, f"Spectral (k={k})", f"{out_prefix}_spectral.png")

    profiles = {
        "kmeans": top_dishes_by_cluster(cities, dishes, X, km),
        "hier": top_dishes_by_cluster(cities, dishes, X, hier),
        "spectral": top_dishes_by_cluster(cities, dishes, X, spec),
    }
    with open(f"{out_prefix}_profiles.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "clusters": profiles}, f, ensure_ascii=False, indent=2)

    # согласие методов: ARI (устойчив к перестановке номеров кластеров).
    # Доля (label_a == label_b) здесь нельзя: у KMeans/hier/spectral нумерация произвольная.
    agree = {
        "metric": "adjusted_rand_index",
        "kmeans_vs_hier": float(adjusted_rand_score(km, hier)),
        "kmeans_vs_spectral": float(adjusted_rand_score(km, spec)),
        "hier_vs_spectral": float(adjusted_rand_score(hier, spec)),
    }
    with open(f"{out_prefix}_agreement.json", "w", encoding="utf-8") as f:
        json.dump(agree, f, indent=2)

    print("готово, файлы с префиксом", out_prefix)


if __name__ == "__main__":
    main()
