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
| `data/city_dishes.json` | города × блюда, упоминания и нормализованные частоты | корпус для примера 2 |
| `data/sources_meta.json` | метаданные сбора | пишет `collect_data.py` |

Пересобрать новости и товары:

```bash
python collect_data.py
```

Посмотреть сводку по блюдам:

```bash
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

Или с фиксированным k:

```bash
python city_clustering.py --k 3 --output city_clusters
```

Города: Пермь, Кунгур, Казань, Уфа, Москва, СПб, Петрозаводск, Новосибирск, Хабаровск.

Вектор города — нормализованная частотность блюд (сколько сайтов города упоминают блюдо / сколько сайтов всего). Дальше три метода кластеризации и проверка: города одной кухни должны оказаться рядом (например Казань+Уфа, Пермь+Кунгур).

Результаты:

- `city_clusters_labels.csv` — метки кластеров
- `city_clusters_profiles.json` — топ-блюда кластеров
- `city_clusters_*.png` — тепловая карта и разбиения

## Структура проекта

```
collect_data.py       — сбор реальных новостей (RSS) и товаров
preprocess.py         — очистка и токенизация
topic_modeling.py     — Практика 3 (CLI)
city_clustering.py    — Пример №2
collect_dishes.py     — сводка / пересчёт частот по блюдам
data/                 — датасеты
output/               — графики и таблицы после запуска
```

## Выводы

В рамках лабораторной реализованы два блока: тематическое моделирование веб-текстов и кластеризация городов по частотности блюд. Получены воспроизводимые результаты для всех требуемых этапов (данные, CLI, метрики, визуализации).

По тематическому моделированию:

- Подготовлены 2 корпуса из реальных источников: `news` — **876** уникальных документов (RSS BBC/NPR/Guardian/CNN/NYT), `products` — **250** уникальных описаний (DummyJSON + books.toscrape.com).
- Реализованы оба метода из задания: **LDA** (на `CountVectorizer`) и **NMF** (на `TfidfVectorizer`).
- Для новостей при запуске `--dataset news --method lda --topics 8` получен coherence: **0.3400**.
- Для товаров при запуске `--dataset products --method nmf --topics 10` получен coherence: **0.4253**.
- В режиме автоподбора (`--topics auto`) coherence считается по 3..20, а рабочий K выбирается как лучший среди 5..12; для новостей выбран **K=9** с coherence **0.3642**.
- Сохранены артефакты анализа: `*_top_words.png`, `*_doc_topics.csv`, `*_keywords.json`, `*_coherence.json`, а также график подбора `*_coherence.png`.

По кластеризации городов:

- Использована матрица `город × блюдо` (9 городов, 24 блюда) с нормализованной частотностью упоминаний.
- Запущены три метода: **k-means**, **иерархическая**, **спектральная** кластеризация.
- По silhouette для `k=2..6` лучший результат получен при **k=3** (≈ **0.301**).
- Содержательно выделяются стабильные группы:
  - Казань + Уфа (татарский профиль),
  - Пермь + Кунгур (+ Петрозаводск рядом по локальным блюдам),
  - Москва + СПб (+ Новосибирск, Хабаровск) как более “городской” смешанный профиль.
- Сформированы выходные файлы: `city_clusters_labels.csv`, `city_clusters_profiles.json`, `city_clusters_agreement.json`, `city_clusters_k_choice.png`, `city_clusters_heatmap.png`, `city_clusters_*.png`.
