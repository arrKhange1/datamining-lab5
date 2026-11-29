"""
Тематическое моделирование веб-данных (Практика 3).
LDA + NMF, подбор числа тем по coherence, визуализации.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from preprocess import prepare_documents, tokenize

try:
    from wordcloud import WordCloud

    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False


DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")


def load_dataset(name: str):
    """Грузим news / products / mixed."""
    if name == "news":
        rows = json.loads((DATA_DIR / "news.json").read_text(encoding="utf-8"))
        texts = [r.get("text") or r.get("summary") or r.get("title", "") for r in rows]
        return texts, rows
    if name == "products":
        rows = json.loads((DATA_DIR / "products.json").read_text(encoding="utf-8"))
        texts = []
        for r in rows:
            # описание + отзыв, как просили в задании
            parts = [r.get("description", ""), r.get("review", ""), r.get("title", "")]
            texts.append(" ".join(p for p in parts if p))
        return texts, rows
    if name == "mixed":
        t1, r1 = load_dataset("news")
        t2, r2 = load_dataset("products")
        return t1 + t2, r1 + r2
    raise ValueError(f"unknown dataset: {name}")


def plot_top_words(model, feature_names, n_top_words, title, out_path):
    """Рисуем топ-слова по каждой теме (как в примере из лекции)."""
    n_topics = model.components_.shape[0]
    n_cols = 5
    n_rows = int(np.ceil(n_topics / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), sharex=False)
    axes = np.array(axes).reshape(-1)

    for topic_idx, topic in enumerate(model.components_):
        top_features_ind = topic.argsort()[: -n_top_words - 1 : -1]
        top_features = [feature_names[i] for i in top_features_ind]
        weights = topic[top_features_ind]
        ax = axes[topic_idx]
        ax.barh(top_features, weights, height=0.7)
        ax.set_title(f"Topic {topic_idx + 1}", fontsize=12)
        ax.invert_yaxis()

    for j in range(n_topics, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def topics_to_keywords(model, feature_names, n_top_words=10):
    """Ключевые слова с весами для каждой темы."""
    result = []
    for topic_idx, topic in enumerate(model.components_):
        top_idx = topic.argsort()[: -n_top_words - 1 : -1]
        words = [
            {"word": feature_names[i], "weight": float(topic[i])}
            for i in top_idx
        ]
        result.append({"topic": topic_idx, "keywords": words})
    return result


def doc_topic_table(doc_topic, prefix="topic"):
    """Распределение тем по документам."""
    rows = []
    for i, dist in enumerate(doc_topic):
        row = {"doc_id": i}
        for j, v in enumerate(dist):
            row[f"{prefix}_{j}"] = float(v)
        row["main_topic"] = int(np.argmax(dist))
        rows.append(row)
    return pd.DataFrame(rows)


def fit_nmf(texts, n_topics, n_features=1000, n_top_words=10):
    """NMF на TF-IDF."""
    vectorizer = TfidfVectorizer(max_features=n_features, min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    model = NMF(n_components=n_topics, random_state=42, init="nndsvda", max_iter=400)
    W = model.fit_transform(X)
    names = vectorizer.get_feature_names_out()
    return model, names, W, vectorizer


def fit_lda_sklearn(texts, n_topics, n_features=1000):
    """LDA на счётчиках (CountVectorizer), как в лекции."""
    vectorizer = CountVectorizer(max_features=n_features, min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    model = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        learning_method="batch",
        max_iter=20,
    )
    W = model.fit_transform(X)
    names = vectorizer.get_feature_names_out()
    return model, names, W, vectorizer


def build_gensim_corpus(raw_texts):
    """Корпус для gensim (нужен для coherence)."""
    tokenized = [tokenize(t) for t in raw_texts]
    tokenized = [t for t in tokenized if t]
    dictionary = corpora.Dictionary(tokenized)
    dictionary.filter_extremes(no_below=2, no_above=0.9)
    corpus = [dictionary.doc2bow(t) for t in tokenized]
    return tokenized, dictionary, corpus


def coherence_for_k(raw_texts, k, passes=8):
    """Считаем c_v coherence для заданного K."""
    tokenized, dictionary, corpus = build_gensim_corpus(raw_texts)
    if len(dictionary) < 5:
        return 0.0
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=42,
        passes=passes,
        alpha="auto",
    )
    # processes=1 — иначе на macOS иногда падает из‑за spawn
    cm = CoherenceModel(
        model=lda,
        texts=tokenized,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )
    return float(cm.get_coherence())


def pick_topics_auto(raw_texts, k_min=3, k_max=20, out_prefix=None):
    """Подбор K по coherence в диапазоне 3..20."""
    scores = []
    ks = list(range(k_min, k_max + 1))
    print(f"подбираю число тем от {k_min} до {k_max}...")
    for k in ks:
        score = coherence_for_k(raw_texts, k)
        scores.append(score)
        print(f"  K={k}: coherence={score:.4f}")

    # на небольшом корпусе большой K часто завышает score,
    # поэтому для работы берём лучший среди 5..12 (полный график всё равно сохраняем)
    practical = [(k, s) for k, s in zip(ks, scores) if 5 <= k <= 12]
    if practical:
        best_k = max(practical, key=lambda x: x[1])[0]
        best_score = dict(practical)[best_k]
    else:
        best_k = ks[int(np.argmax(scores))]
        best_score = max(scores)
    raw_best = ks[int(np.argmax(scores))]
    print(f"лучший K в диапазоне 5..12: {best_k} (score={best_score:.4f})")
    if raw_best != best_k:
        print(f"(абсолютный max был K={raw_best}, score={max(scores):.4f} — часто шум)")

    if out_prefix:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(ks, scores, marker="o")
        ax.axvline(best_k, color="red", linestyle="--", label=f"best K={best_k}")
        ax.set_xlabel("K (число тем)")
        ax.set_ylabel("coherence (c_v)")
        ax.set_title("Подбор числа тем по coherence")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = f"{out_prefix}_coherence.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        pd.DataFrame({"K": ks, "coherence": scores}).to_csv(
            f"{out_prefix}_coherence.csv", index=False
        )
    return best_k, list(zip(ks, scores))


def maybe_wordclouds(keywords, out_prefix, method):
    """Опциональные облака слов по темам."""
    if not HAS_WORDCLOUD:
        return
    for item in keywords:
        freqs = {w["word"]: max(w["weight"], 1e-6) for w in item["keywords"]}
        wc = WordCloud(width=600, height=400, background_color="white").generate_from_frequencies(
            freqs
        )
        path = f"{out_prefix}_{method}_topic{item['topic']}_cloud.png"
        wc.to_file(path)


def run_method(method, raw_texts, clean_texts, n_topics, out_prefix, n_top_words=10):
    """Запуск одного метода и сохранение результатов."""
    if method == "nmf":
        model, names, W, _ = fit_nmf(clean_texts, n_topics)
        title = f"NMF topics (K={n_topics})"
    elif method == "lda":
        model, names, W, _ = fit_lda_sklearn(clean_texts, n_topics)
        title = f"LDA topics (K={n_topics})"
    else:
        raise ValueError(method)

    keywords = topics_to_keywords(model, names, n_top_words)
    plot_top_words(
        model,
        names,
        n_top_words,
        title,
        f"{out_prefix}_{method}_top_words.png",
    )

    # распределение тем по документам
    df = doc_topic_table(W)
    df.to_csv(f"{out_prefix}_{method}_doc_topics.csv", index=False)

    # ключевые слова
    with open(f"{out_prefix}_{method}_keywords.json", "w", encoding="utf-8") as f:
        json.dump(keywords, f, ensure_ascii=False, indent=2)

    # coherence для выбранного K (через gensim LDA — общая метрика сравнения)
    coh = coherence_for_k(raw_texts, n_topics)
    with open(f"{out_prefix}_{method}_coherence.json", "w", encoding="utf-8") as f:
        json.dump({"method": method, "topics": n_topics, "coherence_c_v": coh}, f, indent=2)

    maybe_wordclouds(keywords, out_prefix, method)
    print(f"{method}: K={n_topics}, coherence≈{coh:.4f}")
    print(f"  картинка: {out_prefix}_{method}_top_words.png")
    return {"method": method, "topics": n_topics, "coherence": coh, "keywords": keywords}


def parse_topics(value: str):
    if value == "auto":
        return "auto"
    return int(value)


def main():
    parser = argparse.ArgumentParser(description="Тематическое моделирование веб-данных")
    parser.add_argument("--dataset", choices=["news", "products", "mixed"], required=True)
    parser.add_argument("--method", choices=["lda", "nmf", "both"], required=True)
    parser.add_argument("--topics", default="10", help="число тем или auto")
    parser.add_argument("--compare", action="store_true", help="сравнить LDA и NMF")
    parser.add_argument("--output", default="topics", help="префикс файлов результата")
    parser.add_argument("--top-words", type=int, default=10)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    # если передали просто имя — кладём в output/
    out_prefix = args.output
    if not os.path.dirname(out_prefix):
        out_prefix = str(OUTPUT_DIR / out_prefix)

    raw_texts, _rows = load_dataset(args.dataset)
    clean_texts = prepare_documents(raw_texts)
    # пустые документы выкидываем аккуратно
    paired = [(r, c) for r, c in zip(raw_texts, clean_texts) if c.strip()]
    raw_texts = [p[0] for p in paired]
    clean_texts = [p[1] for p in paired]
    print(f"датасет={args.dataset}, документов={len(clean_texts)}")

    topics_arg = parse_topics(args.topics)
    if topics_arg == "auto":
        n_topics, _ = pick_topics_auto(raw_texts, out_prefix=out_prefix)
    else:
        n_topics = topics_arg

    methods = []
    if args.method == "both" or args.compare:
        methods = ["lda", "nmf"]
    else:
        methods = [args.method]

    results = []
    for m in methods:
        results.append(
            run_method(m, raw_texts, clean_texts, n_topics, out_prefix, args.top_words)
        )

    if len(results) > 1:
        # короткое сравнение в один файл
        cmp = [
            {"method": r["method"], "topics": r["topics"], "coherence": r["coherence"]}
            for r in results
        ]
        with open(f"{out_prefix}_compare.json", "w", encoding="utf-8") as f:
            json.dump(cmp, f, ensure_ascii=False, indent=2)
        print("сравнение сохранено:", f"{out_prefix}_compare.json")


if __name__ == "__main__":
    main()
