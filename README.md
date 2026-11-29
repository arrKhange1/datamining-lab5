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

Датасеты в формате прошлой практики (новости и товары), но расширены до 200+ документов, чтобы темы нормально находились.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Данные

| Файл | Что внутри |
|------|------------|
| `data/news.json` | 224 новости (текст + title/summary/source) |
| `data/products.json` | 228 товаров (описание + отзыв) |
| `data/city_dishes.json` | города × блюда, упоминания и нормализованные частоты |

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
python topic_modeling.py --dataset products --method nmf --topics 15 --output product_categories
```

Подбор числа тем сам (coherence 3..20):

```bash
python topic_modeling.py --dataset news --method lda --topics auto --output news_topics
```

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
preprocess.py         — очистка и токенизация
topic_modeling.py     — Практика 3 (CLI)
city_clustering.py    — Пример №2
collect_dishes.py     — сводка / пересчёт частот по блюдам
data/                 — датасеты
output/               — графики и таблицы после запуска
```

## Короткие выводы

- NMF на TF-IDF обычно даёт более «острые» темы, LDA — более размытые.
- `--topics auto` удобно для старта, но итоговый K всё равно лучше глянуть глазами по словам темы.
- По блюдам три метода кластеризации дают похожие группы: татарская кухня, уральская/северная и крупные города с «городской» едой (пицца/суши/рамен).
