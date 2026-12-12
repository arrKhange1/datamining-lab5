"""
Сбор реальных датасетов для практики 3.

Новости — публичные RSS (BBC, NPR, Guardian и др.).
Товары — DummyJSON products API + каталог books.toscrape.com.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import feedparser
import requests
from bs4 import BeautifulSoup

DATA_DIR = Path("data")
HEADERS = {
    "User-Agent": "datamining-lab5/1.0 (student lab; educational use)"
}

NEWS_FEEDS = [
    ("bbc", "https://feeds.bbci.co.uk/news/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/uk/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/health/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/news/education/rss.xml"),
    ("bbc", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ("npr", "https://feeds.npr.org/1001/rss.xml"),
    ("npr", "https://feeds.npr.org/1006/rss.xml"),
    ("npr", "https://feeds.npr.org/1019/rss.xml"),
    ("npr", "https://feeds.npr.org/1007/rss.xml"),
    ("guardian", "https://www.theguardian.com/world/rss"),
    ("guardian", "https://www.theguardian.com/uk-news/rss"),
    ("guardian", "https://www.theguardian.com/technology/rss"),
    ("guardian", "https://www.theguardian.com/business/rss"),
    ("guardian", "https://www.theguardian.com/science/rss"),
    ("guardian", "https://www.theguardian.com/culture/rss"),
    ("guardian", "https://www.theguardian.com/sport/rss"),
    ("cnn", "http://rss.cnn.com/rss/edition.rss"),
    ("cnn", "http://rss.cnn.com/rss/edition_world.rss"),
    ("cnn", "http://rss.cnn.com/rss/edition_technology.rss"),
    ("cnn", "http://rss.cnn.com/rss/money_news_international.rss"),
    ("nyt", "https://rss.nytimes.com/services/xml/rss/nyt/World.xml"),
    ("nyt", "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml"),
    ("nyt", "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"),
    ("nyt", "https://rss.nytimes.com/services/xml/rss/nyt/Science.xml"),
    ("nyt", "https://rss.nytimes.com/services/xml/rss/nyt/Sports.xml"),
]


def clean_html(text: str) -> str:
    if not text:
        return ""
    text = BeautifulSoup(text, "lxml").get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def collect_news(min_docs=200):
    seen = set()
    rows = []
    for source, url in NEWS_FEEDS:
        try:
            parsed = feedparser.parse(url)
        except Exception as e:
            print("feed fail", url, e)
            continue
        print(f"feed {source}: {len(parsed.entries)} from {url}")
        for e in parsed.entries:
            link = (e.get("link") or "").strip()
            title = clean_html(e.get("title", ""))
            if not link or not title:
                continue
            key = link.lower()
            if key in seen:
                continue
            summary = clean_html(e.get("summary") or e.get("description") or "")
            # полный текст для моделирования = title + summary
            text = (title + ". " + summary).strip()
            if len(text.split()) < 8:
                continue
            seen.add(key)
            published = e.get("published") or e.get("updated") or ""
            rows.append(
                {
                    "id": len(rows) + 1,
                    "title": title,
                    "date": published,
                    "url": link,
                    "summary": summary,
                    "text": text,
                    "source": source,
                    "feed": url,
                }
            )
        if len(rows) >= min_docs * 2:
            # набрали с запасом
            pass
        time.sleep(0.2)

    # уникальность по тексту
    uniq = []
    seen_text = set()
    for r in rows:
        tkey = re.sub(r"\s+", " ", r["text"].lower())
        if tkey in seen_text:
            continue
        seen_text.add(tkey)
        r["id"] = len(uniq) + 1
        uniq.append(r)

    print(f"news unique docs: {len(uniq)}")
    return uniq


def collect_dummyjson_products():
    rows = []
    # total ~194
    for skip in range(0, 300, 100):
        url = f"https://dummyjson.com/products?limit=100&skip={skip}"
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        products = r.json().get("products", [])
        if not products:
            break
        for p in products:
            title = clean_html(p.get("title", ""))
            desc = clean_html(p.get("description", ""))
            reviews = p.get("reviews") or []
            review_texts = [clean_html(x.get("comment", "")) for x in reviews if x.get("comment")]
            review = " ".join(review_texts) if review_texts else ""
            text_parts = [title, desc, review]
            body = " ".join(x for x in text_parts if x)
            if len(body.split()) < 8:
                continue
            rows.append(
                {
                    "id": len(rows) + 1,
                    "title": title,
                    "price": p.get("price"),
                    "rating": p.get("rating"),
                    "store": "dummyjson.com",
                    "url": f"https://dummyjson.com/products/{p.get('id')}",
                    "description": desc,
                    "review": review,
                    "category": p.get("category") or "unknown",
                    "source": "dummyjson",
                }
            )
        time.sleep(0.2)
    print(f"dummyjson products: {len(rows)}")
    return rows


def scrape_books_toscrape(max_pages=50):
    """Реальный каталог books.toscrape.com — описания с карточек товаров."""
    base = "https://books.toscrape.com/"
    catalogue = "https://books.toscrape.com/catalogue/"
    rows = []
    page_url = urljoin(base, "catalogue/page-1.html")
    page_i = 1

    while page_url and page_i <= max_pages:
        print(f"books page {page_i}: {page_url}")
        resp = requests.get(page_url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        books = soup.select("article.product_pod h3 a")
        for a in books:
            rel = a.get("href")
            book_url = urljoin(catalogue, rel)
            try:
                br = requests.get(book_url, headers=HEADERS, timeout=30)
                br.raise_for_status()
            except Exception as e:
                print("book fail", book_url, e)
                continue
            bsoup = BeautifulSoup(br.text, "lxml")
            title = clean_html(bsoup.select_one("div.product_main h1").get_text())
            desc_el = bsoup.select_one("#product_description")
            desc = ""
            if desc_el:
                nxt = desc_el.find_next_sibling("p")
                if nxt:
                    desc = clean_html(nxt.get_text())
            price_el = bsoup.select_one("p.price_color")
            price = clean_html(price_el.get_text()) if price_el else ""
            # rating class like "star-rating Three"
            rating_el = bsoup.select_one("p.star-rating")
            rating = ""
            if rating_el:
                classes = rating_el.get("class", [])
                rating = next((c for c in classes if c != "star-rating"), "")
            cat_el = bsoup.select("ul.breadcrumb li a")
            category = clean_html(cat_el[-1].get_text()) if len(cat_el) >= 2 else "books"
            # отзывов на сайте нет — берём описание как основной текст,
            # а в review кладём категорию/рейтинг как короткий комментарий витрины
            review = f"Store rating: {rating}. Category: {category}."
            if len((title + " " + desc).split()) < 8:
                continue
            rows.append(
                {
                    "id": len(rows) + 1,
                    "title": title,
                    "price": price,
                    "rating": rating.lower() if rating else "",
                    "store": "books.toscrape.com",
                    "url": book_url,
                    "description": desc or title,
                    "review": review,
                    "category": category,
                    "source": "books.toscrape",
                }
            )
            time.sleep(0.15)
        next_a = soup.select_one("li.next a")
        if next_a and next_a.get("href"):
            page_url = urljoin(page_url, next_a["href"])
            page_i += 1
        else:
            break

    print(f"books.toscrape products: {len(rows)}")
    return rows


def merge_products(min_docs=200):
    dummy = collect_dummyjson_products()
    # если dummy уже достаточно — всё равно добавим books для разнообразия и объёма
    books = scrape_books_toscrape(max_pages=15)  # ~300 книг
    rows = []
    seen = set()
    for p in dummy + books:
        key = (p.get("store"), p.get("title", "").lower())
        if key in seen:
            continue
        seen.add(key)
        p = dict(p)
        p["id"] = len(rows) + 1
        rows.append(p)
        if len(rows) >= max(min_docs, 220):
            # наберём чуть больше минимума
            if len(rows) >= 250:
                break
    print(f"products total unique: {len(rows)}")
    return rows


def save_json(path: Path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path, "n=", len(rows))


def main():
    DATA_DIR.mkdir(exist_ok=True)
    meta = {
        "collected_at": datetime.utcnow().isoformat() + "Z",
        "news_sources": "public RSS feeds (BBC, NPR, Guardian, CNN, NYT)",
        "products_sources": "dummyjson.com products API + books.toscrape.com catalogue",
    }

    news = collect_news(min_docs=200)
    if len(news) < 200:
        raise SystemExit(f"not enough news: {len(news)}")
    save_json(DATA_DIR / "news.json", news)

    products = merge_products(min_docs=200)
    if len(products) < 200:
        raise SystemExit(f"not enough products: {len(products)}")
    save_json(DATA_DIR / "products.json", products)

    (DATA_DIR / "sources_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("done")


if __name__ == "__main__":
    main()
