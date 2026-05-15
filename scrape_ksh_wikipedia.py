"""Download plain-text articles from the Ripuarian (Kölsch) Wikipedia.

Pulls article titles from https://ksh.wikipedia.org via the MediaWiki API
and saves the plain-text body of each one (no menus, no infobox markup,
no nav elements) to ``text_files/wiki/<sanitised_title>.txt``.

Idempotent: if the destination file already exists, the article is skipped
and no network request is made for its content. Re-running the script
therefore resumes where the previous run left off.

Usage
-----
    python scrape_ksh_wikipedia.py                     # default: 500 articles
    python scrape_ksh_wikipedia.py --max-articles 5000
    python scrape_ksh_wikipedia.py --start-from "Köln" --max-articles 100
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Iterator

import requests
from bs4 import BeautifulSoup

# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #

API_URL = "https://ksh.wikipedia.org/w/api.php"
OUTPUT_DIR = Path(__file__).resolve().parent / "text_files" / "wiki"

# Wikimedia asks all bots/scripts to identify themselves with a contactable UA.
USER_AGENT = (
    "ksh-wiki-scraper/1.0 "
    "(fine-tuning data collection; aleksandr@mobilabsolutions.com)"
)

# Politeness delay between content fetches (seconds). The MediaWiki API has
# no hard rate limit but recommends staying under a few requests per second.
REQUEST_DELAY = 0.3

# How many titles to ask for per `list=allpages` page (max allowed = 500).
TITLES_PER_LISTING = 500

# How many articles to fetch text for in a single `prop=extracts` call.
# `exlimit=20` is the API maximum when `explaintext=true` is set.
EXTRACTS_BATCH_SIZE = 20


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitise_filename(title: str) -> str:
    """Convert an article title into a safe filename (no path separators)."""
    name = _INVALID_FILENAME_CHARS.sub("_", title)
    name = name.strip().strip(".").replace(" ", "_")
    # Most filesystems cap filenames at 255 bytes; leave room for ".txt".
    return name[:240] or "untitled"


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def iter_article_titles(
    session: requests.Session,
    start_from: str | None = None,
) -> Iterator[str]:
    """Yield mainspace article titles in alphabetical order, paging via the API."""
    params: dict[str, str | int] = {
        "action": "query",
        "list": "allpages",
        "apnamespace": 0,             # main article namespace only
        "apfilterredir": "nonredirects",
        "aplimit": TITLES_PER_LISTING,
        "format": "json",
        "formatversion": 2,
    }
    if start_from:
        params["apfrom"] = start_from

    while True:
        response = session.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()

        for page in payload.get("query", {}).get("allpages", []):
            yield page["title"]

        cont = payload.get("continue")
        if not cont:
            return
        params.update(cont)


# CSS selectors for chrome we want to drop from the parsed HTML before
# extracting text. The rendered HTML returned by `action=parse` is just the
# article body (no site-wide nav), but it can still contain infoboxes,
# navboxes, footnote markers, edit links, etc.
_HTML_REMOVE_SELECTORS = (
    "style",
    "script",
    "sup.reference",
    "sup.noprint",
    "span.mw-editsection",
    "table.infobox",
    "table.navbox",
    "table.vertical-navbox",
    "table.metadata",
    "table.ambox",
    "div.navbox",
    "div.hatnote",
    "div.printfooter",
    "div.thumb",
    "div.mw-references-wrap",
    "ol.references",
    "[role=navigation]",
    "[role=note]",
)


_BLOCK_TAGS = {
    "p", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "div", "tr", "dt", "dd", "blockquote", "pre", "br",
}


def _html_to_plain_text(html: str) -> str:
    """Strip Wikipedia chrome from rendered HTML and return clean prose.

    Inline tags inside a paragraph or list item are joined with spaces so
    sentences stay on one line; block-level tags become newline boundaries.
    """
    soup = BeautifulSoup(html, "html.parser")
    for selector in _HTML_REMOVE_SELECTORS:
        for tag in soup.select(selector):
            tag.decompose()

    # Insert an explicit newline marker after each block-level tag, then
    # collapse the result with a single-space separator. This keeps
    # "<p>foo <b>bar</b> baz</p>" as one line instead of three.
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append("\n")

    text = soup.get_text(" ")
    # Squash runs of horizontal whitespace, then trim per line.
    lines = []
    for raw in text.splitlines():
        cleaned = re.sub(r"[ \t]+", " ", raw).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def fetch_parsed_text(session: requests.Session, title: str) -> str | None:
    """Fallback for titles where `prop=extracts` returns nothing.

    Hits `action=parse&prop=text` for the rendered HTML and strips it to text.
    """
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "redirects": 1,
        "disableeditsection": 1,
        "disabletoc": 1,
        "format": "json",
        "formatversion": 2,
    }
    response = session.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        return None
    html = payload.get("parse", {}).get("text")
    if not html:
        return None
    cleaned = _html_to_plain_text(html)
    return cleaned or None


def fetch_extracts(
    session: requests.Session,
    titles: list[str],
) -> dict[str, str]:
    """Return a {title: plain_text_extract} dict for up to EXTRACTS_BATCH_SIZE titles."""
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,             # plain text, no HTML/wikitext
        "exsectionformat": "plain",   # no "== Heading ==" markers
        "exlimit": "max",
        "titles": "|".join(titles),
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    }
    response = session.get(API_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    # Map redirected titles back to the names we requested so the caller can
    # match results to the input list.
    redirect_map = {r["to"]: r["from"] for r in payload.get("query", {}).get("redirects", [])}

    out: dict[str, str] = {}
    for page in payload.get("query", {}).get("pages", []):
        if page.get("missing") or "extract" not in page:
            continue
        canonical_title = page["title"]
        original_title = redirect_map.get(canonical_title, canonical_title)
        out[original_title] = page["extract"]
    return out


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-articles",
        type=int,
        default=500,
        help="Stop after this many NEW articles have been saved (default: 500).",
    )
    parser.add_argument(
        "--start-from",
        type=str,
        default=None,
        help="Begin listing from this title (alphabetical). Useful to resume.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory to write .txt files into (default: {OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()

    saved = 0
    skipped_existing = 0
    pending: list[tuple[str, Path]] = []  # (title, target_path) waiting for a batched fetch

    def flush_batch() -> int:
        """Fetch extracts for the queued titles and write them to disk."""
        nonlocal pending
        if not pending:
            return 0
        titles = [title for title, _ in pending]
        try:
            extracts = fetch_extracts(session, titles)
        except requests.RequestException as exc:
            print(f"  ! API error fetching {len(titles)} titles: {exc}", file=sys.stderr)
            pending = []
            return 0

        written = 0
        for title, target in pending:
            text = extracts.get(title)
            if not text or not text.strip():
                # `prop=extracts` is unreliable for date stubs, list-heavy
                # pages and template-driven articles. Fall back to rendering
                # the page HTML and stripping it.
                try:
                    text = fetch_parsed_text(session, title)
                except requests.RequestException as exc:
                    print(f"  ! fallback failed for {title!r}: {exc}", file=sys.stderr)
                    text = None
                time.sleep(REQUEST_DELAY)
                if not text or not text.strip():
                    print(f"  - {title!r}: empty extract, skipped")
                    continue
                source_note = " (via parse fallback)"
            else:
                source_note = ""
            target.write_text(text.strip() + "\n", encoding="utf-8")
            print(f"  + saved {target.name}  ({len(text):,} chars){source_note}")
            written += 1
        pending = []
        time.sleep(REQUEST_DELAY)
        return written

    try:
        for title in iter_article_titles(session, start_from=args.start_from):
            target = args.output_dir / f"{sanitise_filename(title)}.txt"
            if target.exists():
                skipped_existing += 1
                continue

            pending.append((title, target))
            if len(pending) >= EXTRACTS_BATCH_SIZE:
                saved += flush_batch()
                if saved >= args.max_articles:
                    break
        # Drain any remaining queued titles.
        if saved < args.max_articles:
            saved += flush_batch()
    except KeyboardInterrupt:
        print("\nInterrupted — flushing pending batch before exit.")
        saved += flush_batch()

    print(
        f"\nDone. New articles saved: {saved} | "
        f"already-on-disk skipped: {skipped_existing} | "
        f"output dir: {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
