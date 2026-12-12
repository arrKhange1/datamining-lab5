"""
Сбор упоминаний блюд по городам из веба (Пример №2).

Источники:
1) ru.wikipedia.org — готовые страницы кухни + 1 короткий search
2) ru.wikivoyage.org — страница города
3) кулинарные RSS — ленты качаются один раз

Чтобы не ловить 429: мало запросов, паузы, retry при Too Many Requests.
norm_freq = mentions / sites_per_city
"""

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATA_PATH = Path("data/city_dishes.json")

WIKI_API = "https://ru.wikipedia.org/w/api.php"
VOYAGE_API = "https://ru.wikivoyage.org/w/api.php"

FOOD_RSS = [
    "https://www.povarenok.ru/rss/recipes/",
    "https://www.povarenok.ru/rss/articles/",
    "https://www.gastronom.ru/rss",
    "https://vkusnyblog.ru/feed/",
]

CITIES = [
    "Пермь",
    "Кунгур",
    "Казань",
    "Уфа",
    "Москва",
    "СПб",
    "Петрозаводск",
    "Новосибирск",
    "Хабаровск",
]

CITY_QUERY = {
    "Пермь": "Пермь",
    "Кунгур": "Кунгур",
    "Казань": "Казань",
    "Уфа": "Уфа",
    "Москва": "Москва",
    "СПб": "Санкт-Петербург",
    "Петрозаводск": "Петрозаводск",
    "Новосибирск": "Новосибирск",
    "Хабаровск": "Хабаровск",
}

# seed-страницы + потом search, цель ~10–12 источников на город
CITY_SEED_PAGES = {
    "Пермь": {
        "wikipedia": [
            "Пермь",
            "Русская кухня",
            "Пельмени",
            "Пирожки",
            "Блины",
            "Щи",
            "Борщ",
            "Шашлык",
        ],
        "wikivoyage": ["Пермь"],
        "search": ["кухня Пермь", "блюда Перми", "Пермский край еда"],
    },
    "Кунгур": {
        "wikipedia": [
            "Кунгур",
            "Пермский край",
            "Русская кухня",
            "Пельмени",
            "Пирожки",
            "Блины",
            "Щи",
        ],
        "wikivoyage": ["Кунгур"],
        "search": ["кухня Кунгур", "блюда Кунгура", "Пермский край кухня"],
    },
    "Казань": {
        "wikipedia": [
            "Казань",
            "Татарская кухня",
            "Эчпочмак",
            "Чак-чак",
            "Беляш",
            "Губадия",
            "Кыстыбый",
            "Чебуреки",
        ],
        "wikivoyage": ["Казань"],
        "search": ["блюда Казани", "татарская кухня Казань", "кухня Казани"],
    },
    "Уфа": {
        "wikipedia": [
            "Уфа",
            "Башкирская кухня",
            "Татарская кухня",
            "Кумыс",
            "Эчпочмак",
            "Чак-чак",
            "Беляш",
            "Шашлык",
        ],
        "wikivoyage": ["Уфа"],
        "search": ["блюда Уфы", "башкирская кухня", "кухня Уфы"],
    },
    "Москва": {
        "wikipedia": [
            "Москва",
            "Русская кухня",
            "Борщ",
            "Блины",
            "Суши",
            "Пицца",
            "Пельмени",
            "Солянка",
            "Окрошка",
        ],
        "wikivoyage": ["Москва"],
        "search": ["кухня Москвы", "блюда Москвы", "еда в Москве"],
    },
    "СПб": {
        "wikipedia": [
            "Санкт-Петербург",
            "Русская кухня",
            "Уха",
            "Блины",
            "Пирожки",
            "Суши",
            "Пицца",
            "Рамен",
            "Щи",
        ],
        "wikivoyage": ["Санкт-Петербург"],
        "search": ["кухня Санкт-Петербурга", "блюда Петербурга", "еда в Питере"],
    },
    "Петрозаводск": {
        "wikipedia": [
            "Петрозаводск",
            "Карельская кухня",
            "Калитки",
            "Карелия",
            "Уха",
            "Блины",
            "Пирожки",
            "Русская кухня",
        ],
        "wikivoyage": ["Петрозаводск"],
        "search": ["кухня Петрозаводска", "карельская кухня", "блюда Карелии"],
    },
    "Новосибирск": {
        "wikipedia": [
            "Новосибирск",
            "Русская кухня",
            "Позы",
            "Пельмени",
            "Шашлык",
            "Пирожки",
            "Борщ",
            "Рамен",
        ],
        "wikivoyage": ["Новосибирск"],
        "search": ["кухня Новосибирска", "блюда Новосибирска", "сибирская кухня"],
    },
    "Хабаровск": {
        "wikipedia": [
            "Хабаровск",
            "Русская кухня",
            "Позы",
            "Строганина",
            "Рамен",
            "Суши",
            "Пельмени",
            "Шашлык",
        ],
        "wikivoyage": ["Хабаровск"],
        "search": ["кухня Хабаровска", "блюда Хабаровска", "дальневосточная кухня"],
    },
}

CITY_ALIASES = {
    "СПб": ["спб", "санкт-петербург", "питер", "петербург"],
    "Пермь": ["пермь", "перми", "пермский"],
    "Кунгур": ["кунгур", "кунгура"],
    "Казань": ["казань", "казани", "татарстан", "татарск"],
    "Уфа": ["уфа", "уфы", "башкортостан", "башкир"],
    "Москва": ["москва", "москвы", "московск"],
    "Петрозаводск": ["петрозаводск", "карелия", "карельск"],
    "Новосибирск": ["новосибирск", "новосибирска", "сибир"],
    "Хабаровск": ["хабаровск", "хабаровска", "дальн"],
}

DISHES = [
    "пельмени",
    "эчпочмак",
    "чак-чак",
    "беляш",
    "губадия",
    "борщ",
    "щи",
    "блины",
    "уха",
    "шашлык",
    "окрошка",
    "вареники",
    "пирожки",
    "суши",
    "пицца",
    "рамен",
    "строганина",
    "позы",
    "калитки",
    "кумыс",
    "харчо",
    "солянка",
    "драники",
    "чебуреки",
]

DISH_ALIASES = {
    "эчпочмак": ["эчпочмак", "учпочмак", "эчпочмаки"],
    "чак-чак": ["чак-чак", "чакчак", "чак чак"],
    "беляш": ["беляш", "беляши"],
    "губадия": ["губадия", "губадию"],
    "пельмени": ["пельмени", "пельмень", "пельменей"],
    "блины": ["блины", "блин", "блинов"],
    "пирожки": ["пирожки", "пирожок", "пирожков"],
    "позы": ["позы", "буузы", "поза"],
    "калитки": ["калитки", "калитка"],
    "вареники": ["вареники", "вареник"],
    "чебуреки": ["чебуреки", "чебурек"],
    "драники": ["драники", "драник"],
    "борщ": ["борщ", "борща"],
    "щи": ["щи", "щей"],
    "уха": ["уха", "уху"],
    "шашлык": ["шашлык", "шашлыка", "шашлыки"],
    "окрошка": ["окрошка", "окрошку"],
    "суши": ["суши", "суси"],
    "пицца": ["пицца", "пиццы", "пиццу"],
    "рамен": ["рамен", "рамэн"],
    "строганина": ["строганина", "строганину"],
    "кумыс": ["кумыс", "кумыса"],
    "харчо": ["харчо"],
    "солянка": ["солянка", "солянку"],
}


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "datamining-lab5/1.0 (student lab; contact: lab@local)"}
    )
    # мало ретраев: иначе при плохом SSL/сети «висит» минутами без вывода
    retry = Retry(
        total=1,
        connect=0,
        read=1,
        backoff_factor=0.5,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def api_get(session: requests.Session, api: str, params: dict, sleep_s: float = 0.3):
    """GET с короткой паузой; 429 — максимум 2 повтора, иначе fail-fast."""
    last_err = None
    for attempt in range(3):
        time.sleep(sleep_s)
        try:
            r = session.get(api, params=params, timeout=(8, 20))
        except requests.RequestException as e:
            last_err = e
            print(f"  net fail ({type(e).__name__}), попытка {attempt + 1}/3")
            continue
        if r.status_code == 429:
            wait = 2 + attempt * 2
            print(f"  429, жду {wait}с...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"wiki API fail: {api} ({last_err})")


def page_mentions_dish(text: str, dish: str) -> bool:
    text_l = text.lower()
    for v in DISH_ALIASES.get(dish, [dish]):
        v = v.lower()
        if len(v) <= 3:
            if re.search(rf"(?<![а-яёa-z]){re.escape(v)}(?![а-яёa-z])", text_l):
                return True
        elif v in text_l:
            return True
    return False


def text_mentions_city(text: str, city: str) -> bool:
    text_l = text.lower()
    for alias in CITY_ALIASES.get(city, [CITY_QUERY[city].lower()]):
        if alias.lower() in text_l:
            return True
    return False


def mw_extract_one(session, api: str, title: str):
    """Одна страница за запрос: batch extracts у Wikipedia часто возвращает пусто."""
    data = api_get(
        session,
        api,
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exlimit": 1,
            "titles": title,
            "format": "json",
            "utf8": 1,
            "redirects": 1,
        },
        sleep_s=0.6,
    )
    base = (
        "https://ru.wikivoyage.org/wiki/"
        if "wikivoyage" in api
        else "https://ru.wikipedia.org/wiki/"
    )
    source = "wikivoyage" if "wikivoyage" in api else "wikipedia"
    for page in data.get("query", {}).get("pages", {}).values():
        if page.get("missing") is not None:
            return None
        text = page.get("extract") or ""
        real_title = page.get("title") or title
        if real_title and len(text) > 60:
            return {
                "title": real_title,
                "url": base + real_title.replace(" ", "_"),
                "text": text,
                "source": source,
            }
    return None


def mw_extract_many(session, api: str, titles):
    pages = []
    src = "voyage" if "wikivoyage" in api else "wiki"
    for title in titles:
        print(f"  {src}: {title}...", flush=True)
        try:
            page = mw_extract_one(session, api, title)
        except Exception as e:
            print(f"  extract fail {title}: {e}", flush=True)
            continue
        if page:
            pages.append(page)
            print(f"    ok ({len(page['text'])} символов)", flush=True)
        else:
            print("    пусто/нет страницы", flush=True)
    return pages


def mw_search(session, api: str, query: str, limit: int = 2):
    data = api_get(
        session,
        api,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
            "utf8": 1,
        },
    )
    return [hit["title"] for hit in data.get("query", {}).get("search", [])]


def parse_rss_items(xml_text: str):
    items = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return items
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
        text = f"{title}. {desc}".strip()
        if text:
            items.append({"title": title, "url": link, "text": text, "source": "rss"})
    if not items:
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall(".//a:entry", ns):
            title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
            link_el = entry.find("a:link", ns)
            link = link_el.get("href") if link_el is not None else ""
            summary = entry.findtext("a:summary", default="", namespaces=ns) or ""
            summary = re.sub(r"<[^>]+>", " ", summary)
            text = f"{title}. {summary}".strip()
            if text:
                items.append({"title": title, "url": link, "text": text, "source": "rss"})
    return items


def fetch_rss_pool(session: requests.Session, max_items_per_feed: int = 60):
    pool = []
    for url in FOOD_RSS:
        try:
            time.sleep(0.3)
            r = session.get(url, timeout=(6, 15))
            if r.status_code >= 400:
                print(f"rss fail {url}: HTTP {r.status_code}")
                continue
            items = parse_rss_items(r.text)[:max_items_per_feed]
            print(f"rss {url}: {len(items)} items")
            pool.extend(items)
        except Exception as e:
            print(f"rss fail {url}: {type(e).__name__}: {e}")
    return pool


def dedupe_pages(pages):
    uniq = []
    seen = set()
    for p in pages:
        key = (p.get("url") or p.get("title") or "").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def collect_city(
    session,
    city: str,
    rss_pool,
    rss_per_city: int = 5,
    target_pages: int = 12,
    skip_wiki: bool = False,
):
    seeds = CITY_SEED_PAGES[city]
    pages = []

    if not skip_wiki:
        # 1) Wikipedia seed pages
        pages += mw_extract_many(session, WIKI_API, seeds["wikipedia"])

        # если wiki совсем недоступна — не долбим остальные запросы
        if not pages:
            print("  wiki недоступна, дальше только RSS для этого города")
        else:
            # 2) Wikivoyage seed + search города
            voyage_titles = list(seeds["wikivoyage"])
            try:
                voyage_titles += mw_search(
                    session, VOYAGE_API, CITY_QUERY[city], limit=3
                )
            except Exception as e:
                print(f"  voyage search fail [{city}]: {e}")
            pages += mw_extract_many(session, VOYAGE_API, voyage_titles[:4])

            # 3) Wikipedia search-запросы из seed
            search_titles = []
            for q in seeds.get("search", [])[:3]:
                try:
                    search_titles += mw_search(session, WIKI_API, q, limit=3)
                except Exception as e:
                    print(f"  wiki search fail [{city}] {q}: {e}")
            have = {p["title"] for p in pages}
            search_titles = [t for t in search_titles if t not in have]
            pages += mw_extract_many(session, WIKI_API, search_titles[:6])

    # 4) RSS
    rss_hits = [it for it in rss_pool if text_mentions_city(it["text"], city)]
    pages += rss_hits[:rss_per_city]

    pages = dedupe_pages(pages)

    # если всё ещё мало — добираем ещё search (только если wiki уже отвечала)
    if not skip_wiki and pages and any(p.get("source") == "wikipedia" for p in pages):
        if len(pages) < target_pages:
            need = target_pages - len(pages)
            q = CITY_QUERY[city]
            try:
                more = mw_search(
                    session, WIKI_API, f"традиционные блюда {q}", limit=need + 2
                )
                have = {p["title"] for p in pages}
                more = [t for t in more if t not in have]
                pages += mw_extract_many(session, WIKI_API, more[:need])
                pages = dedupe_pages(pages)
            except Exception as e:
                print(f"  top-up search fail [{city}]: {e}")

    # оставляем до 15 источников на город
    return pages[:15]


def collect_all(
    rss_per_city: int = 5, target_pages: int = 12, skip_wiki: bool = False
):
    session = make_session()
    print("качаю RSS один раз...")
    rss_pool = fetch_rss_pool(session)

    mentions = {}
    sites_per_city = {}
    sources = {}

    for city in CITIES:
        print(f"собираю: {city}")
        try:
            pages = collect_city(
                session,
                city,
                rss_pool,
                rss_per_city=rss_per_city,
                target_pages=target_pages,
                skip_wiki=skip_wiki,
            )
        except Exception as e:
            print(f"  city fail [{city}]: {e}")
            pages = []

        # повтор seed только если wiki включена и уже хоть что-то пришло
        if (
            not skip_wiki
            and len(pages) < 8
            and any(p.get("source") == "wikipedia" for p in pages)
        ):
            print(f"  мало страниц ({len(pages)}), повтор seed через 4с...")
            time.sleep(4)
            try:
                pages = dedupe_pages(
                    pages
                    + mw_extract_many(
                        session, WIKI_API, CITY_SEED_PAGES[city]["wikipedia"]
                    )
                )
            except Exception as e:
                print(f"  retry fail [{city}]: {e}")

        n = len(pages)
        sites_per_city[city] = n
        sources[city] = [
            {
                "title": p.get("title", ""),
                "url": p.get("url", ""),
                "source": p.get("source", ""),
            }
            for p in pages
        ]
        mentions[city] = {
            dish: sum(1 for p in pages if page_mentions_dish(p["text"], dish))
            for dish in DISHES
        }
        top = sorted(mentions[city].items(), key=lambda x: -x[1])[:3]
        print(f"  страниц={n}; топ: {', '.join(f'{d}={c}' for d, c in top)}")

    empty = [c for c, n in sites_per_city.items() if n == 0]
    if empty:
        print("WARNING: пустые города:", ", ".join(empty))
    low = [c for c, n in sites_per_city.items() if 0 < n < 8]
    if low:
        print("WARNING: мало сайтов (<8):", ", ".join(f"{c}={sites_per_city[c]}" for c in low))

    norm_freq = {}
    for city in CITIES:
        n = sites_per_city[city] or 1
        norm_freq[city] = {dish: round(mentions[city][dish] / n, 4) for dish in DISHES}

    return {
        "cities": CITIES,
        "dishes": DISHES,
        "sites_per_city": sites_per_city,
        "mentions": mentions,
        "norm_freq": norm_freq,
        "meta": {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "sources": [
                "ru.wikipedia.org API",
                "ru.wikivoyage.org API",
                "food RSS feeds",
            ],
            "rss_feeds": FOOD_RSS,
            "method": "seed cuisine/city pages + optional search + RSS; rate-limited",
            "pages": sources,
        },
    }


def rebuild_norm(path=DATA_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for city in data["cities"]:
        n_sites = data["sites_per_city"][city]
        for dish in data["dishes"]:
            m = data["mentions"][city][dish]
            data["norm_freq"][city][dish] = round(m / n_sites, 4) if n_sites else 0.0
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"пересчитал norm_freq для {len(data['cities'])} городов")
    return data


def summary(path=DATA_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    print("города:", ", ".join(data["cities"]))
    print("блюд в словаре:", len(data["dishes"]))
    meta = data.get("meta") or {}
    if meta.get("sources"):
        print("источники:", ", ".join(meta["sources"]))
    for city in data["cities"]:
        items = sorted(data["norm_freq"][city].items(), key=lambda x: -x[1])[:3]
        top = ", ".join(f"{d}={v:.2f}" for d, v in items)
        print(f"  {city}: сайтов={data['sites_per_city'][city]}; топ: {top}")


def main():
    parser = argparse.ArgumentParser(
        description="Сбор блюд по городам: wiki + wikivoyage + RSS"
    )
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--collect", action="store_true", help="собрать данные из веба")
    parser.add_argument("--rebuild", action="store_true", help="пересчитать norm_freq")
    parser.add_argument("--rss-per-city", type=int, default=5)
    parser.add_argument("--target-pages", type=int, default=12, help="цель страниц на город")
    parser.add_argument(
        "--skip-wiki",
        action="store_true",
        help="не ходить в Wikipedia/Wikivoyage (только RSS)",
    )
    args = parser.parse_args()

    if args.collect:
        data = collect_all(
            rss_per_city=args.rss_per_city,
            target_pages=args.target_pages,
            skip_wiki=args.skip_wiki,
        )
        Path(args.data).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("сохранено:", args.data)
    elif args.rebuild:
        rebuild_norm(args.data)

    if Path(args.data).exists():
        summary(args.data)
    else:
        print("нет файла данных — запусти с --collect")


if __name__ == "__main__":
    main()
