# Zero-Cost AI Newsroom

Aggregates, filters, and formats daily technical news into a clean Markdown report and a styled HTML page.

## Features

- **RSS Feed Aggregation**: Monitors TechCrunch, HackerNews, and Reddit feeds using `feedparser` and Reddit's JSON API.
- **Keyword Scoring**: Uses NLTK to remove stop-words and score articles by keyword frequency. Only articles above a configurable threshold are kept.
- **Link Validation**: Uses Playwright (headless) + BeautifulSoup to visit top article links and verify they contain real article content.
- **Report Generation**: Produces `daily_report.md` (Markdown) and `index.html` (Tailwind CSS grid) via Jinja2 templates.

## Quick Start

```bash
pip install -r requirements.txt
playwright install chromium
playwright install-deps chromium
python newsroom.py --topic "Advanced Python Automation"
```

## Usage

```
python newsroom.py --topic "Your Topic" --threshold 5 --output-dir ./output --validate-top 3
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--topic` | Advanced Python Automation | Topic keywords to filter news |
| `--threshold` | 5 | Minimum keyword score to include an article |
| `--output-dir` | `.` | Directory for generated files |
| `--validate-top` | 3 | Number of top articles to validate with Playwright |
| `--skip-validation` | false | Skip Playwright link validation |

## Tech Stack

- Python 3.10+
- feedparser, nltk, beautifulsoup4, playwright, jinja2, requests
