"""
Zero-Cost AI Newsroom
Aggregates, filters, and formats daily technical news into clean Markdown and HTML reports.
"""

import argparse
import asyncio
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import nltk
import requests
from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ensure NLTK data is available
# ---------------------------------------------------------------------------
NLTK_DATA_DIR = os.path.join(os.path.expanduser("~"), "nltk_data")


def ensure_nltk_data():
    """Download required NLTK data if not already present."""
    for resource in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True, download_dir=NLTK_DATA_DIR)


# ---------------------------------------------------------------------------
# RSS Feed Sources
# ---------------------------------------------------------------------------
RSS_FEEDS = {
    "TechCrunch": "https://techcrunch.com/feed/",
    "HackerNews": "https://hnrss.org/newest?points=50",
    "Reddit": "https://www.reddit.com/r/technology/.rss",
}

REDDIT_JSON_SUBREDDITS = [
    "technology",
    "programming",
    "machinelearning",
]

# ---------------------------------------------------------------------------
# Feed Aggregation
# ---------------------------------------------------------------------------


def fetch_rss_feeds() -> list[dict]:
    """Fetch articles from RSS feeds using feedparser."""
    articles = []
    for source, url in RSS_FEEDS.items():
        logger.info("Fetching RSS feed: %s", source)
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:30]:
                title = entry.get("title", "")
                link = entry.get("link", "")
                summary = entry.get("summary", entry.get("description", ""))
                # Strip HTML tags from summary
                if summary:
                    summary = BeautifulSoup(summary, "html.parser").get_text(separator=" ", strip=True)
                published = entry.get("published", entry.get("updated", "N/A"))
                articles.append({
                    "title": title,
                    "link": link,
                    "summary": summary[:500] if summary else "",
                    "published": published,
                    "source": source,
                    "score": 0,
                    "validated": False,
                })
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", source, exc)
    return articles


def fetch_reddit_json() -> list[dict]:
    """Fetch articles from Reddit using their free JSON API."""
    articles = []
    headers = {"User-Agent": "ZeroCostAINewsroom/1.0"}
    for subreddit in REDDIT_JSON_SUBREDDITS:
        url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit=25"
        logger.info("Fetching Reddit JSON: r/%s", subreddit)
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            for child in data.get("data", {}).get("children", []):
                post = child.get("data", {})
                title = post.get("title", "")
                link = post.get("url", "")
                selftext = post.get("selftext", "")[:500]
                created_utc = post.get("created_utc", 0)
                published = (
                    datetime.fromtimestamp(created_utc, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    if created_utc
                    else "N/A"
                )
                articles.append({
                    "title": title,
                    "link": link,
                    "summary": selftext if selftext else title,
                    "published": published,
                    "source": f"Reddit r/{subreddit}",
                    "score": 0,
                    "validated": False,
                })
        except Exception as exc:
            logger.warning("Failed to fetch Reddit r/%s: %s", subreddit, exc)
    return articles


def aggregate_feeds() -> list[dict]:
    """Aggregate articles from all sources."""
    articles = fetch_rss_feeds()
    articles.extend(fetch_reddit_json())
    logger.info("Total articles aggregated: %d", len(articles))
    return articles


# ---------------------------------------------------------------------------
# Keyword Scoring
# ---------------------------------------------------------------------------

DEFAULT_KEYWORDS = [
    "agent", "llm", "open source", "ai", "machine learning",
    "deep learning", "neural network", "transformer", "gpt",
    "automation", "python", "nlp", "chatbot", "generative",
    "fine-tuning", "rag", "retrieval", "embedding", "vector",
    "langchain", "openai", "anthropic", "huggingface",
]


def build_keyword_set(topic: str, extra_keywords: list[str] | None = None) -> list[str]:
    """Build a keyword set from the topic and default keywords."""
    keywords = list(DEFAULT_KEYWORDS)
    # Tokenize the topic and add its words as keywords
    topic_tokens = word_tokenize(topic.lower())
    stop_words = set(stopwords.words("english"))
    topic_keywords = [w for w in topic_tokens if w.isalnum() and w not in stop_words]
    keywords.extend(topic_keywords)
    if extra_keywords:
        keywords.extend([k.lower() for k in extra_keywords])
    return list(set(keywords))


def score_article(article: dict, keywords: list[str], stop_words: set) -> int:
    """
    Score an article based on keyword frequency.
    Combines title (weighted 2x) and summary text.
    Removes stop-words before counting.
    """
    text = f"{article['title']} {article['title']} {article['summary']}"
    tokens = word_tokenize(text.lower())
    filtered_tokens = [t for t in tokens if t.isalnum() and t not in stop_words]

    score = 0
    for keyword in keywords:
        kw_parts = keyword.split()
        if len(kw_parts) == 1:
            score += filtered_tokens.count(keyword)
        else:
            # Multi-word keyword: check in original lowered text
            score += text.lower().count(keyword)
    return score


def filter_articles(articles: list[dict], topic: str, threshold: int = 5) -> list[dict]:
    """Score and filter articles, keeping only those with score > threshold."""
    ensure_nltk_data()
    stop_words = set(stopwords.words("english"))
    keywords = build_keyword_set(topic)
    logger.info("Keywords: %s", keywords)

    scored = []
    for article in articles:
        article["score"] = score_article(article, keywords, stop_words)
        if article["score"] > threshold:
            scored.append(article)

    scored.sort(key=lambda a: a["score"], reverse=True)
    logger.info("Articles after filtering (score > %d): %d", threshold, len(scored))
    return scored


# ---------------------------------------------------------------------------
# Link Validation with Playwright + BeautifulSoup
# ---------------------------------------------------------------------------


async def validate_links(articles: list[dict], top_n: int = 3) -> list[dict]:
    """
    Use Playwright (headless) to visit the top N links.
    Extract main article text with BeautifulSoup to verify it's a real article.
    """
    from playwright.async_api import async_playwright

    top_articles = articles[:top_n]
    logger.info("Validating top %d article links with Playwright...", len(top_articles))

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        )

        for article in top_articles:
            url = article["link"]
            logger.info("Validating: %s", url)
            try:
                page = await context.new_page()
                await page.goto(url, timeout=20000, wait_until="domcontentloaded")
                html = await page.content()
                await page.close()

                soup = BeautifulSoup(html, "html.parser")

                # Remove scripts, styles, navs, footers
                for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    tag.decompose()

                # Try common article containers
                main_content = (
                    soup.find("article")
                    or soup.find("main")
                    or soup.find("div", class_=re.compile(r"(content|article|post|entry)", re.I))
                    or soup.body
                )

                text = main_content.get_text(separator=" ", strip=True) if main_content else ""

                # An article is considered valid if we can extract at least 200 chars of content
                if len(text) >= 200:
                    article["validated"] = True
                    # Update summary if we got better content
                    if len(article["summary"]) < 100:
                        article["summary"] = text[:500]
                    logger.info("  -> Valid (%d chars extracted)", len(text))
                else:
                    article["validated"] = False
                    logger.info("  -> Invalid or too short (%d chars)", len(text))

            except Exception as exc:
                article["validated"] = False
                logger.warning("  -> Validation failed for %s: %s", url, exc)

        await browser.close()

    return articles


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def generate_reports(articles: list[dict], topic: str, output_dir: str = ".") -> tuple[str, str]:
    """Generate daily_report.md and index.html using Jinja2 templates."""
    template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
    env = Environment(loader=FileSystemLoader(template_dir), autoescape=False)

    generated_at = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    context = {
        "topic": topic,
        "articles": articles,
        "generated_at": generated_at,
    }

    # Generate Markdown report
    md_template = env.get_template("report.md.j2")
    md_content = md_template.render(**context)
    md_path = os.path.join(output_dir, "daily_report.md")
    Path(md_path).write_text(md_content, encoding="utf-8")
    logger.info("Generated: %s", md_path)

    # Generate HTML report (enable autoescape for HTML)
    html_env = Environment(loader=FileSystemLoader(template_dir), autoescape=True)
    html_template = html_env.get_template("index.html.j2")
    html_content = html_template.render(**context)
    html_path = os.path.join(output_dir, "index.html")
    Path(html_path).write_text(html_content, encoding="utf-8")
    logger.info("Generated: %s", html_path)

    return md_path, html_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main():
    parser = argparse.ArgumentParser(description="Zero-Cost AI Newsroom")
    parser.add_argument(
        "--topic",
        type=str,
        default="Advanced Python Automation",
        help="Topic to filter news for (default: 'Advanced Python Automation')",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=5,
        help="Minimum keyword score to include an article (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory to write output files (default: current directory)",
    )
    parser.add_argument(
        "--validate-top",
        type=int,
        default=3,
        help="Number of top articles to validate with Playwright (default: 3)",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip Playwright link validation",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Zero-Cost AI Newsroom")
    logger.info("Topic: %s", args.topic)
    logger.info("Score threshold: %d", args.threshold)
    logger.info("=" * 60)

    # Step 1: Aggregate feeds
    logger.info("Step 1: Aggregating feeds...")
    articles = aggregate_feeds()

    if not articles:
        logger.warning("No articles fetched. Check your internet connection.")
        sys.exit(1)

    # Step 2: Filter by keyword score
    logger.info("Step 2: Filtering articles by keyword score...")
    filtered = filter_articles(articles, args.topic, threshold=args.threshold)

    if not filtered:
        logger.warning(
            "No articles passed the score threshold of %d. "
            "Lowering threshold to 2 and retrying...",
            args.threshold,
        )
        filtered = filter_articles(articles, args.topic, threshold=2)

    if not filtered:
        logger.warning("Still no articles. Keeping top 10 by score regardless of threshold.")
        all_scored = sorted(articles, key=lambda a: a["score"], reverse=True)
        filtered = all_scored[:10]

    # Step 3: Validate top links
    if not args.skip_validation:
        logger.info("Step 3: Validating top article links...")
        filtered = await validate_links(filtered, top_n=args.validate_top)
    else:
        logger.info("Step 3: Skipping link validation (--skip-validation)")

    # Step 4: Generate reports
    logger.info("Step 4: Generating reports...")
    md_path, html_path = generate_reports(filtered, args.topic, output_dir)

    logger.info("=" * 60)
    logger.info("Done! Reports generated:")
    logger.info("  Markdown: %s", md_path)
    logger.info("  HTML:     %s", html_path)
    logger.info("=" * 60)

    return html_path


if __name__ == "__main__":
    html_file = asyncio.run(main())
