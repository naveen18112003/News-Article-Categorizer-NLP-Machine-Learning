import argparse
import os
import csv
import time
from pathlib import Path
from collections import defaultdict
import logging

import requests
import feedparser
try:
    from newspaper import Article  # lazy import may fail if lxml html_clean not installed
except Exception:
    Article = None

import pandas as pd
from sklearn.utils import resample

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


RSS_FEEDS = {
    "business": [
        "http://feeds.bbci.co.uk/news/business/rss.xml",
        "https://www.cnbc.com/id/10001147/device/rss/rss.html",
    ],
    "sports": [
        "http://feeds.bbci.co.uk/sport/rss.xml?edition=uk",
        "https://www.espn.com/espn/rss/news",
    ],
    "politics": [
        "http://feeds.bbci.co.uk/news/politics/rss.xml",
    ],
    "technology": [
        "http://feeds.bbci.co.uk/news/technology/rss.xml",
        "http://feeds.arstechnica.com/arstechnica/index",
    ],
    "entertainment": [
        "http://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
        "https://www.variety.com/feed/",
    ],
}


def fetch_newsapi(category, api_key, page_size=100, max_pages=2):
    records = []
    base = "https://newsapi.org/v2/top-headlines"
    for page in range(1, max_pages + 1):
        params = {
            "apiKey": api_key,
            "category": category,
            "pageSize": page_size,
            "page": page,
            "language": "en",
        }
        resp = requests.get(base, params=params, timeout=15)
        if resp.status_code != 200:
            logging.warning("NewsAPI returned %s for category %s", resp.status_code, category)
            break
        data = resp.json()
        for a in data.get("articles", []):
            records.append({
                "title": a.get("title") or "",
                "text": (a.get("content") or "") or (a.get("description") or ""),
                "source": a.get("source", {}).get("name"),
                "url": a.get("url"),
                "publishedAt": a.get("publishedAt"),
                "category": category,
            })
        if page >= (data.get("totalResults", 0) // page_size) + 1:
            break
        time.sleep(1)
    return records


def fetch_rss_and_parse(feeds_by_category, max_per_feed=50):
    records = []
    for cat, feeds in feeds_by_category.items():
        for feed in feeds:
            logging.info("Parsing feed %s for category %s", feed, cat)
            d = feedparser.parse(feed)
            count = 0
            for entry in d.entries:
                if count >= max_per_feed:
                    break
                url = entry.get("link") or entry.get("id")
                title = entry.get("title", "")
                if Article is not None:
                    try:
                        art = Article(url)
                        art.download()
                        art.parse()
                        text = art.text or entry.get("summary", "") or title
                    except Exception:
                        text = entry.get("summary", "") or title
                else:
                    text = entry.get("summary", "") or title
                records.append({
                    "title": title,
                    "text": text,
                    "source": entry.get("source", {}).get("title") or "",
                    "url": url,
                    "publishedAt": entry.get("published") or entry.get("updated"),
                    "category": cat,
                })
                count += 1
                time.sleep(0.5)
    return records


def clean_and_dedupe(records, min_chars=50):
    df = pd.DataFrame(records)
    df = df.dropna(subset=["text", "category"])
    df["text"] = df["text"].astype(str).str.strip()
    df["title"] = df.get("title", "").astype(str)
    df = df[df["text"].str.len() >= min_chars]
    df = df.drop_duplicates(subset=["url", "title", "text"])
    return df.reset_index(drop=True)


def balance_dataset(df, target_per_class=None):
    if target_per_class is None:
        # set to median class size * 2 as heuristic
        sizes = df["category"].value_counts()
        target_per_class = int(max(1, sizes.median() * 2))
    parts = []
    for cat, sub in df.groupby("category"):
        if len(sub) >= target_per_class:
            parts.append(sub.sample(target_per_class, random_state=42))
        else:
            up = resample(sub, replace=True, n_samples=target_per_class, random_state=42)
            parts.append(up)
    return pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Collect news articles into a CSV")
    parser.add_argument("--mode", choices=("newsapi", "rss"), default="rss")
    parser.add_argument("--out", default="data/expanded.csv")
    parser.add_argument("--newsapi-pages", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--balance", action="store_true", help="Balance classes (oversample) to uniform size")
    parser.add_argument("--target-per-class", type=int, default=None)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    if args.mode == "newsapi":
        api_key = os.environ.get("NEWSAPI_KEY")
        if not api_key:
            raise RuntimeError("Set NEWSAPI_KEY env var for NewsAPI mode")
        for cat in RSS_FEEDS.keys():
            logging.info("Fetching NewsAPI category: %s", cat)
            records.extend(fetch_newsapi(cat, api_key, max_pages=args.newsapi_pages))
    else:
        records = fetch_rss_and_parse(RSS_FEEDS)

    df = clean_and_dedupe(records, min_chars=args.min_chars)
    logging.info("Collected %d articles before balancing", len(df))

    if args.balance:
        df = balance_dataset(df, target_per_class=args.target_per_class)
        logging.info("Balanced dataset size: %d", len(df))

    df.to_csv(out_path, index=False, encoding="utf-8")
    logging.info("Saved %s", out_path)


if __name__ == "__main__":
    main()