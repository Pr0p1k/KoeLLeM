"""Scrape Kölsch song lyrics from the Akademie för uns kölsche Sproch.

Walks through every ``Kategorie`` of the song search at
https://www.koelsch-akademie.de/liedersammlung, follows each result to the
song detail page (e.g. ``/liedersammlung/song/de-lockerei``) and saves the
song's **Quelltext** (source text) and **Schreibweise der Akademie**
(Academy spelling) — but *not* the German Übersetzung — into
``text_files/songs/<slug>.txt``.

Each output file looks like::

    <Title>

    <source-text lyrics>

    <Academy-spelling lyrics>

Idempotent: songs whose file already exists on disk are skipped without a
network request, so re-running resumes where the previous run left off.

Usage
-----
    python scrape_ksh_songs.py                       # all categories
    python scrape_ksh_songs.py --max-songs 50        # cap output (per run)
    python scrape_ksh_songs.py --category Karneval   # one Kategorie only
    python scrape_ksh_songs.py --output-dir path/to/songs
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #

BASE_URL = "https://www.koelsch-akademie.de"
INDEX_URL = f"{BASE_URL}/liedersammlung"

OUTPUT_DIR = Path(__file__).resolve().parent / "text_files" / "songs"

USER_AGENT = (
    "ksh-songs-scraper/1.0 "
    "(fine-tuning data collection; aleksandr@mobilabsolutions.com)"
)

# Politeness delay between requests (seconds).
REQUEST_DELAY = 0.4

# Safety cap on the number of result pages to walk per category.
MAX_PAGES_PER_CATEGORY = 1000

# Headings on the song detail page that mark the three lyrics sections.
SECTION_QUELLTEXT = "Quelltext"
SECTION_SCHREIBWEISE = "Schreibweise der Akademie"
SECTION_UEBERSETZUNG = "Übersetzung"


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitise_filename(name: str) -> str:
    """Convert any string into a safe filename (no path separators)."""
    cleaned = _INVALID_FILENAME_CHARS.sub("_", name)
    cleaned = cleaned.strip().strip(".").replace(" ", "_")
    return cleaned[:240] or "untitled"


def slug_from_url(url: str) -> str | None:
    """Return the trailing slug from a song URL, e.g. ``de-lockerei``."""
    path = urlparse(url).path.rstrip("/")
    if "/liedersammlung/song/" not in path:
        return None
    return path.rsplit("/", 1)[-1] or None


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "de,en;q=0.7",
        }
    )
    return session


def get_html(session: requests.Session, url: str, **kwargs) -> BeautifulSoup:
    response = session.get(url, timeout=60, **kwargs)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def post_html(
    session: requests.Session,
    url: str,
    data: dict[str, str],
) -> BeautifulSoup:
    response = session.post(url, data=data, timeout=60)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


# --------------------------------------------------------------------------- #
# Form discovery                                                               #
# --------------------------------------------------------------------------- #


def _find_search_form(soup: BeautifulSoup) -> Tag:
    """Return the <form> element that drives the song search.

    Matches by id (``searchform``), by class (``m-ls-form``), or by the
    ``tx_kasongs_songs`` extbase prefix on any of its inputs — the live
    site uses ``tx_kasongs_songs[searchRequest][...]`` for fields and
    ``tx_kasongs_songs[__referrer][...]`` / ``[__trustedProperties]`` for
    hidden state.
    """
    for form in soup.find_all("form"):
        if (form.get("id") or "").lower() == "searchform":
            return form
        classes = form.get("class") or []
        if "m-ls-form" in classes:
            return form
        for inp in form.find_all(("input", "select", "textarea")):
            name = inp.get("name") or ""
            if name.startswith("tx_kasongs_songs"):
                return form
    raise RuntimeError(
        "Could not locate the song search form on the Liedersammlung index page. "
        "The site layout may have changed."
    )


def _find_category_select(form: Tag) -> Tag:
    """Return the <select> element that holds the Kategorie dropdown."""
    for select in form.find_all("select"):
        name = select.get("name", "")
        if "category" in name.lower() or "kategorie" in name.lower():
            return select
    raise RuntimeError(
        "Could not locate the Kategorie <select> in the song search form."
    )


def _form_hidden_fields(form: Tag) -> dict[str, str]:
    """Collect the hidden inputs the form needs for a valid submission."""
    out: dict[str, str] = {}
    for inp in form.find_all("input"):
        if (inp.get("type") or "").lower() != "hidden":
            continue
        name = inp.get("name")
        if not name:
            continue
        out[name] = inp.get("value") or ""
    return out


def _form_action_url(form: Tag) -> str:
    action = form.get("action") or ""
    return urljoin(INDEX_URL + "/", action) if action else INDEX_URL


def discover_categories(soup: BeautifulSoup) -> tuple[Tag, list[tuple[str, str]]]:
    """Return ``(form, [(label, value), ...])`` for every Kategorie option.

    The first option is typically the empty placeholder ("keine Kategorie")
    and is filtered out.
    """
    form = _find_search_form(soup)
    select = _find_category_select(form)
    categories: list[tuple[str, str]] = []
    for option in select.find_all("option"):
        label = option.get_text(strip=True)
        value = option.get("value")
        if value is None or value == "":
            continue
        if not label:
            continue
        categories.append((label, value))
    if not categories:
        raise RuntimeError("Kategorie <select> contained no usable <option>s.")
    return form, categories


# --------------------------------------------------------------------------- #
# Search execution                                                             #
# --------------------------------------------------------------------------- #


def submit_category_search(
    session: requests.Session,
    form: Tag,
    category_value: str,
) -> BeautifulSoup:
    """Submit the search form filtered to a single Kategorie value."""
    data = _form_hidden_fields(form)
    select_name = _find_category_select(form).get("name") or ""
    if select_name:
        data[select_name] = category_value

    # Include the submit button name=value if the form has one — TYPO3 forms
    # sometimes need it to know the form was actually posted.
    for btn in form.find_all(("button", "input")):
        if (btn.get("type") or "").lower() == "submit":
            name = btn.get("name")
            if name:
                data[name] = btn.get("value") or "1"

    method = (form.get("method") or "post").lower()
    action = _form_action_url(form)
    if method == "get":
        return get_html(session, action, params=data)
    return post_html(session, action, data)


def extract_song_links(soup: BeautifulSoup) -> list[tuple[str, str]]:
    """Return ``[(title, absolute_url), ...]`` for every song result on the page.

    Looks for anchors pointing at song detail pages, in either the
    slug-based form (``/liedersammlung/song/<slug>``) or the legacy
    extbase form (``?tx_kasongs_songs[action]=show&...&song=<id>``).
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        absolute = urljoin(BASE_URL + "/", href)
        path = urlparse(absolute).path
        query = urlparse(absolute).query
        is_slug_song = "/liedersammlung/song/" in path
        is_extbase_song = (
            "tx_kasongs_songs%5Baction%5D=show" in query
            or "tx_kasongs_songs[action]=show" in query
        ) and ("tx_kasongs_songs%5Bsong%5D=" in query or "tx_kasongs_songs[song]=" in query)
        if not (is_slug_song or is_extbase_song):
            continue
        if absolute in seen:
            continue
        seen.add(absolute)
        title = a.get_text(strip=True) or slug_from_url(absolute) or absolute
        out.append((title, absolute))
    return out


def find_next_page_url(soup: BeautifulSoup, current_url: str) -> str | None:
    """Return the URL of the next page of results, if any."""
    # TYPO3's pagination widget tends to emit links with rel="next" or visible
    # "Nächste Seite" / ">" labels.
    for a in soup.find_all("a", href=True):
        rel = a.get("rel") or []
        text = a.get_text(strip=True).lower()
        if "next" in rel or text in {"›", ">", ">>", "nächste", "nächste seite", "weiter"}:
            return urljoin(current_url, a["href"])
    return None


def iter_songs_in_category(
    session: requests.Session,
    form: Tag,
    category_label: str,
    category_value: str,
) -> Iterator[tuple[str, str]]:
    """Yield ``(title, absolute_url)`` for every song listed under the Kategorie."""
    print(f"\n[search] Kategorie: {category_label}  (value={category_value})")

    soup = submit_category_search(session, form, category_value)
    time.sleep(REQUEST_DELAY)

    # The submission redirects to a results URL; we don't always know it from
    # `requests`' response object inside `submit_category_search`, but
    # pagination links use absolute or root-relative URLs anyway.
    current_url = INDEX_URL

    pages_seen = 0
    yielded_urls: set[str] = set()
    while True:
        pages_seen += 1
        page_links = extract_song_links(soup)
        new_links = [(t, u) for (t, u) in page_links if u not in yielded_urls]
        print(f"  page {pages_seen}: {len(new_links)} new song links")
        for title, url in new_links:
            yielded_urls.add(url)
            yield title, url

        next_url = find_next_page_url(soup, current_url)
        if not next_url or pages_seen >= MAX_PAGES_PER_CATEGORY:
            break
        soup = get_html(session, next_url)
        current_url = next_url
        time.sleep(REQUEST_DELAY)


# --------------------------------------------------------------------------- #
# Song detail extraction                                                       #
# --------------------------------------------------------------------------- #


_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "summary", "legend", "strong", "b"}
# Block-level tags that always force a line break in rendered text. ``<br>``
# is a soft line break only — it gets a newline but it does *not* mark its
# parent as a "container" of other blocks (otherwise a <p>...text<br>...</p>
# paragraph would be falsely skipped).
_LINEBREAK_TAGS = {
    "p", "li", "div", "tr", "dt", "dd", "blockquote", "pre", "br",
    "h1", "h2", "h3", "h4", "h5", "h6",
}
_CONTAINER_BLOCK_TAGS = _LINEBREAK_TAGS - {"br"}


def _is_leaf_block(tag: Tag) -> bool:
    """A block-level tag whose subtree contains no other block-level tag.

    These are the elements we render directly — wrappers (e.g. a <div> full
    of <p>s) are skipped so their children aren't double-counted.
    """
    if tag.name not in _CONTAINER_BLOCK_TAGS:
        return False
    for descendant in tag.find_all(True):
        if descendant is tag:
            continue
        if descendant.name in _CONTAINER_BLOCK_TAGS:
            return False
    return True


def _node_to_lines(node: Tag) -> list[str]:
    """Render an HTML subtree to text, one line per block-level element."""
    # Drop noise.
    for selector in ("script", "style", "[role=navigation]"):
        for tag in node.select(selector):
            tag.decompose()
    # Newline boundary after each line-breaking tag, then collapse whitespace.
    clone = BeautifulSoup(str(node), "html.parser")
    for tag in clone.find_all(_LINEBREAK_TAGS):
        tag.append("\n")
    text = clone.get_text(" ")
    lines: list[str] = []
    for raw in text.splitlines():
        cleaned = re.sub(r"[ \t]+", " ", raw).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _is_heading_with_text(tag: Tag, target: str) -> bool:
    if tag.name not in _HEADING_TAGS:
        return False
    own_text = tag.get_text(strip=True)
    return own_text.lower() == target.lower()


def _find_heading(soup: BeautifulSoup, target: str) -> Tag | None:
    for tag in soup.find_all(list(_HEADING_TAGS)):
        if _is_heading_with_text(tag, target):
            return tag
    # Sometimes the headers are wrapped in <span> or rendered as a button
    # inside an accordion. Fall back to any element whose entire trimmed
    # text is exactly the target string (and no children share that text).
    for tag in soup.find_all(True):
        if not isinstance(tag, Tag):
            continue
        if tag.name in {"html", "body", "head", "main", "article", "section"}:
            continue
        if tag.get_text(strip=True).lower() != target.lower():
            continue
        # Skip if the tag has a child with the same exact text — pick the
        # innermost match.
        if any(
            isinstance(c, Tag) and c.get_text(strip=True).lower() == target.lower()
            for c in tag.find_all(True, recursive=False)
        ):
            continue
        return tag
    return None


def _extract_section(
    soup: BeautifulSoup,
    start_label: str,
    end_labels: tuple[str, ...],
) -> str | None:
    """Return text between the heading ``start_label`` and the next of ``end_labels``.

    The text is rendered with one newline per block-level HTML element so the
    line breaks of the lyrics are preserved.
    """
    start = _find_heading(soup, start_label)
    if start is None:
        return None

    # Collect every "next" element in document order until we hit a heading
    # that announces one of the terminating sections. Render only leaf-level
    # block tags so wrapper <div>s don't duplicate their children.
    pieces: list[str] = []
    for descendant in start.next_elements:
        if not isinstance(descendant, Tag):
            continue
        if any(_is_heading_with_text(descendant, lbl) for lbl in end_labels):
            break
        # Skip if this tag is an ancestor of `start` (so we don't double up).
        if start in descendant.find_parents():
            continue
        if _is_leaf_block(descendant):
            for line in _node_to_lines(descendant):
                pieces.append(line)
    text = "\n".join(pieces).strip()
    return text or None


def extract_song_title(soup: BeautifulSoup) -> str | None:
    """Best-effort song title extraction.

    Falls back through (1) the page <h1>/<h2> headings, (2) the "Titel" cell
    of the metadata table, (3) the URL slug.
    """
    # The metadata table has a "Titel" header cell with the song name in the
    # adjacent <td>. Look for it explicitly.
    for tr in soup.find_all("tr"):
        cells = tr.find_all(("th", "td"))
        if len(cells) < 2:
            continue
        head = cells[0].get_text(strip=True).rstrip(":")
        if head.lower() in {"titel", "title"}:
            value = cells[1].get_text(strip=True)
            if value:
                return value
    for tag_name in ("h1", "h2"):
        for h in soup.find_all(tag_name):
            text = h.get_text(strip=True)
            if text and text.lower() not in {
                "kölsche liedersammlung",
                "liedersammlung",
                "akademie för uns kölsche sproch",
            }:
                return text
    return None


def _extract_lyrics_blocks(soup: BeautifulSoup) -> dict[str, str]:
    """Return ``{section_label: rendered_text}`` from the live lyrics markup.

    Each song page wraps the three lyric variants in a structured block::

        <div class="m-ls-lyrics">
          <div class="m-ls-lyrics__item">
            <div class="m-ls-lyrics__head">Quelltext</div>
            <div class="m-ls-lyrics__text">
              <b><p>Title</p></b>
              <p>Line 1</p>
              ...
            </div>
          </div>
          <div class="m-ls-lyrics__item">
            <div class="m-ls-lyrics__head">Schreibweise der Akademie</div>
            <div class="m-ls-lyrics__text"> ... </div>
          </div>
          <div class="m-ls-lyrics__item">
            <div class="m-ls-lyrics__head">Übersetzung</div>
            <div class="m-ls-lyrics__text"> ... </div>
          </div>
        </div>
    """
    out: dict[str, str] = {}
    for item in soup.select("div.m-ls-lyrics__item"):
        head = item.select_one("div.m-ls-lyrics__head")
        text_div = item.select_one("div.m-ls-lyrics__text")
        if head is None or text_div is None:
            continue
        label = head.get_text(strip=True)
        if not label:
            continue
        rendered = "\n".join(_node_to_lines(text_div)).strip()
        if rendered:
            out[label] = rendered
    return out


def extract_song_sections(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    """Return ``(quelltext, schreibweise_der_akademie)``."""
    # Fast path: structured ``m-ls-lyrics`` block on every koelsch-akademie
    # song page. Falls back to the generic heading walker if a future
    # template change drops those classes.
    blocks = _extract_lyrics_blocks(soup)
    if blocks:
        return blocks.get(SECTION_QUELLTEXT), blocks.get(SECTION_SCHREIBWEISE)

    quelltext = _extract_section(
        soup, SECTION_QUELLTEXT, (SECTION_SCHREIBWEISE, SECTION_UEBERSETZUNG)
    )
    schreibweise = _extract_section(
        soup, SECTION_SCHREIBWEISE, (SECTION_UEBERSETZUNG, SECTION_QUELLTEXT)
    )
    return quelltext, schreibweise


def format_song_text(
    title: str | None,
    quelltext: str | None,
    schreibweise: str | None,
) -> str:
    """Compose the on-disk representation of a song.

    Layout: ``<title>`` followed by a blank line, then the Quelltext block,
    then a blank line, then the Schreibweise der Akademie block. The two
    sections are concatenated without any header markers — the caller is
    expected to skip songs where both sections are empty before saving.
    """
    parts: list[str] = []
    if title:
        parts.append(title)
        parts.append("")
    quelltext_clean = (quelltext or "").strip()
    schreibweise_clean = (schreibweise or "").strip()
    if quelltext_clean:
        parts.append(quelltext_clean)
    if quelltext_clean and schreibweise_clean:
        parts.append("")
    if schreibweise_clean:
        parts.append(schreibweise_clean)
    return "\n".join(parts).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-songs",
        type=int,
        default=None,
        help="Stop after this many NEW songs have been saved (default: no limit).",
    )
    parser.add_argument(
        "--category",
        type=str,
        action="append",
        default=None,
        help=(
            "Only scrape this Kategorie label (case-insensitive). "
            "Pass multiple times to scrape several. Default: all categories."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for .txt outputs (default: {OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()

    print(f"[index] GET {INDEX_URL}")
    index_soup = get_html(session, INDEX_URL)
    form, categories = discover_categories(index_soup)
    print(f"[index] discovered {len(categories)} Kategorien")
    for label, value in categories:
        print(f"  - {label!r} (value={value})")

    if args.category:
        wanted = {c.lower() for c in args.category}
        categories = [c for c in categories if c[0].lower() in wanted]
        if not categories:
            print(f"No Kategorie matched {sorted(wanted)!r}", file=sys.stderr)
            return 1

    saved = 0
    skipped_existing = 0
    failed = 0
    seen_urls: set[str] = set()  # de-dupe across overlapping Kategorien

    try:
        for label, value in categories:
            for title_guess, song_url in iter_songs_in_category(
                session, form, label, value
            ):
                if song_url in seen_urls:
                    continue
                seen_urls.add(song_url)

                slug = slug_from_url(song_url) or sanitise_filename(title_guess)
                target = args.output_dir / f"{sanitise_filename(slug)}.txt"
                if target.exists():
                    skipped_existing += 1
                    continue

                try:
                    song_soup = get_html(session, song_url)
                except requests.RequestException as exc:
                    print(f"  ! GET {song_url}: {exc}", file=sys.stderr)
                    failed += 1
                    time.sleep(REQUEST_DELAY)
                    continue

                title = extract_song_title(song_soup) or title_guess
                quelltext, schreibweise = extract_song_sections(song_soup)
                if not quelltext and not schreibweise:
                    # Most likely a "no rights granted" placeholder, or the
                    # heading tags differ. Skip without writing a stub.
                    print(f"  - {slug}: no Quelltext/Schreibweise found, skipped")
                    time.sleep(REQUEST_DELAY)
                    continue

                target.write_text(
                    format_song_text(title, quelltext, schreibweise),
                    encoding="utf-8",
                )
                saved += 1
                lengths = (
                    len(quelltext or ""),
                    len(schreibweise or ""),
                )
                print(
                    f"  + saved {target.name}  "
                    f"(Quelltext={lengths[0]:,} chars, "
                    f"Schreibweise={lengths[1]:,} chars)"
                )
                time.sleep(REQUEST_DELAY)

                if args.max_songs is not None and saved >= args.max_songs:
                    raise StopIteration
    except StopIteration:
        pass
    except KeyboardInterrupt:
        print("\nInterrupted.")

    print(
        f"\nDone. New songs saved: {saved} | "
        f"already-on-disk skipped: {skipped_existing} | "
        f"errors: {failed} | "
        f"output dir: {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
