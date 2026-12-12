# Лабораторная работа №5 (2026-10-17). Интеллектуальный анализ Web-данных

Векторный анализ веб-данных: тематическое моделирование (LDA / NMF) и кластеризация городов по блюдам.

## Что сделано

1. **Практика 3** — пайплайн тематического моделирования:
   - предобработка текстов
   - LDA (на счётчиках) и NMF (на TF-IDF)
   - подбор числа тем по coherence (`--topics auto`)
   - ключевые слова тем, распределения по документам, графики
   - опционально word cloud
2. **Пример №2** — кластеризация городов по частотности блюд:
   - k-means, иерархическая и спектральная кластеризация
   - выбор k по silhouette / методу локтя
   - тепловая карта и PCA-графики

Датасеты собраны из **реальных источников** (RSS и публичные каталоги/API), формат полей совместим с практикой 2.

## Установка

Нужен **Python 3** (лучше **3.9–3.12**).  
На слишком новых версиях (например **3.15**) `gensim` часто не ставится: нет готовых колёс, сборка из исходников падает.

Проверка версии:

```bash
python3 --version
```

Если `python3` указывает на 3.15, создай venv явно через системный 3.9/3.11/3.12, например:

```bash
/usr/bin/python3 -m venv .venv
```

Обычная установка:

```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
pip install -U pip
pip install -r requirements.txt
```

## Данные

| Файл | Что внутри | Откуда |
|------|------------|--------|
| `data/news.json` | 876 новостей (title/summary/text/url/source) | публичные RSS: BBC, NPR, Guardian, CNN, NYT |
| `data/products.json` | 250 товаров (description + review) | DummyJSON products API + books.toscrape.com |
| `data/city_dishes.json` | города × блюда, упоминания и нормализованные частоты | Wikipedia + Wikivoyage + кулинарные RSS |
| `data/sources_meta.json` | метаданные сбора | пишет `collect_data.py` |

Пересобрать новости и товары:

```bash
python collect_data.py
```

Собрать блюда по городам (wiki + wikivoyage + RSS) и посмотреть сводку:

```bash
python collect_dishes.py --collect
python collect_dishes.py
```

## Тематическое моделирование

Новости, LDA, 8 тем:

```bash
python topic_modeling.py --dataset news --method lda --topics 8 --output news_topics
```

Товары, NMF, 10 тем:

```bash
python topic_modeling.py --dataset products --method nmf --topics 10 --output product_categories
```

Подбор числа тем сам (coherence 3..20):

```bash
python topic_modeling.py --dataset news --method lda --topics auto --output news_auto
```

При `--topics auto` coherence считается по всему диапазону **3..20** (график и csv тоже по нему).  
Итоговый K берётся как максимум среди **5..12**: на небольшом корпусе очень большой K часто завышает score, а темы становятся хуже читаемыми. Сырой максимум по 3..20 при этом всё равно видно в логе и на графике.

Сравнение LDA и NMF на смешанном корпусе:

```bash
python topic_modeling.py --dataset mixed --method both --topics 10 --compare --output mixed_compare
```

### Аргументы CLI

- `--dataset` — `news` | `products` | `mixed`
- `--method` — `lda` | `nmf` | `both`
- `--topics` — число или `auto`
- `--compare` — сравнить LDA и NMF
- `--output` — префикс файлов в `output/`

### Что появляется в output/

- `*_top_words.png` — топ-слова по темам
- `*_doc_topics.csv` — распределение тем по документам
- `*_keywords.json` — слова тем с весами
- `*_coherence.json` / `*_coherence.csv` — оценка качества
- `*_compare.json` — если запускали сравнение
- `*_cloud.png` — облака слов (если стоит wordcloud)

## Кластеризация городов

```bash
python city_clustering.py --k auto --output city_clusters
```

Или с фиксированным k (картинки для сравнения k=2 и k=3):

```bash
python city_clustering.py --k 2 --output city_clusters_k2
python city_clustering.py --k 3 --output city_clusters_k3
```

Города: Пермь, Кунгур, Казань, Уфа, Москва, СПб, Петрозаводск, Новосибирск, Хабаровск.

Вектор города — нормализованная частотность блюд (сколько сайтов города упоминают блюдо / сколько сайтов всего). Дальше три метода кластеризации и проверка: города одной кухни должны оказаться рядом (например Казань+Уфа, Пермь+Кунгур).

### Сравнение k=2 и k=3 (KMeans)

**k=2** — Казань+Уфа | остальные:

![KMeans k=2](output/city_clusters_k2_kmeans.png)

**k=3** — Казань+Уфа | Новосибирск+Хабаровск | Пермь, Кунгур, Москва, СПб, Петрозаводск:

![KMeans k=3](output/city_clusters_k3_kmeans.png)

Hierarchical / spectral:

![Hierarchical k=2](output/city_clusters_k2_hier.png)
![Hierarchical k=3](output/city_clusters_k3_hier.png)
![Spectral k=2](output/city_clusters_k2_spectral.png)
![Spectral k=3](output/city_clusters_k3_spectral.png)

Выбор k и тепловая карта:

![Выбор k](output/city_clusters_k3_k_choice.png)
![Тепловая карта](output/city_clusters_k3_heatmap.png)

Также: `city_clusters_k2_labels.csv`, `city_clusters_k3_labels.csv`, `city_clusters_k*_profiles.json`, `city_clusters_k*_agreement.json`.

## Структура проекта

```
collect_data.py       — сбор реальных новостей (RSS) и товаров
preprocess.py         — очистка и токенизация
topic_modeling.py     — Практика 3 (CLI)
city_clustering.py    — Пример №2
collect_dishes.py     — сбор блюд по городам (wiki/wikivoyage/RSS) + сводка
data/                 — датасеты
output/               — графики и таблицы после запуска
```

## Выводы

В рамках лабораторной реализованы два блока: тематическое моделирование веб-текстов и кластеризация городов по частотности блюд. Получены воспроизводимые результаты для всех требуемых этапов (данные, CLI, метрики, визуализации).

По тематическому моделированию:

- Подготовлены 2 корпуса из реальных источников: `news` — **876** уникальных документов (RSS BBC/NPR/Guardian/CNN/NYT), `products` — **250** уникальных описаний (DummyJSON + books.toscrape.com).
- Реализованы оба метода из задания: **LDA** (на `CountVectorizer`) и **NMF** (на `TfidfVectorizer`).
- Для новостей при запуске `--dataset news --method lda --topics 8` получен coherence: **0.4169**.
- Для товаров при запуске `--dataset products --method nmf --topics 10` получен coherence: **0.6294**.
- В режиме автоподбора (`--topics auto`) coherence считается по 3..20, а рабочий K выбирается как лучший среди 5..12.
- Сохранены артефакты анализа: `*_top_words.png`, `*_doc_topics.csv`, `*_keywords.json`, `*_coherence.json`, а также график подбора `*_coherence.png`.

По кластеризации городов:

- Использована матрица `город × блюдо` (9 городов, 24 блюда) с нормализованной частотностью упоминаний.
- Запущены три метода: **k-means**, **иерархическая**, **спектральная** кластеризация; согласие методов считается через Adjusted Rand Index (устойчив к перестановке номеров кластеров).
- Разбиения при **k=2** и **k=3** очень похожи: татарская пара сохраняется, при k=3 из большой группы дополнительно отделяются Новосибирск и Хабаровск. ARI между этими разбиениями ≈ **0.48**.
  - **k=2** (silhouette ≈ **0.52**): Казань + Уфа | Пермь, Кунгур, Москва, СПб, Петрозаводск, Новосибирск, Хабаровск.
  - **k=3** (silhouette ≈ **0.27**): Казань + Уфа | Новосибирск + Хабаровск | Пермь, Кунгур, Москва, СПб, Петрозаводск.
- По silhouette компактнее **k=2**; **k=3** содержательнее (появляется сибирская пара), но кластеры менее чёткие. Пермь и Кунгур близки друг к другу, но по признакам не отделяются от «общего русского» профиля Москвы/СПб.

![KMeans k=2](output/city_clusters_k2_kmeans.png)

![KMeans k=3](output/city_clusters_k3_kmeans.png)
