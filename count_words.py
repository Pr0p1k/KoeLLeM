"""Count words across every .txt file in a scraped corpus folder.

Recurses into subfolders, so pointing this at ``text_files/`` will count
both ``text_files/wiki/*.txt`` and ``text_files/songs/*.txt`` (plus any
other subfolders you add later) in a single run. The summary also
breaks the totals down per immediate subfolder.

Usage
-----
    python count_words.py                   # default: ./text_files (recursive)
    python count_words.py path/to/folder
    python count_words.py --top 20          # show top 20 largest files
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent / "text_files"

# Match runs of word characters, allowing internal apostrophes/hyphens so
# Kölsch tokens like "z'Kölle" or "Mensche-Rääch" count as one word each.
# `\w` with re.UNICODE handles umlauts (ä, ö, ü) correctly.
_WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*", re.UNICODE)


def count_words(text: str) -> int:
    return sum(1 for _ in _WORD_RE.finditer(text))


def _subfolder_label(rel_path: Path) -> str:
    """Return the immediate subfolder name for a path relative to the root.

    ``wiki/Köln.txt`` -> ``"wiki"``; ``Köln.txt`` (root-level) -> ``"."``.
    """
    parts = rel_path.parts
    return parts[0] if len(parts) > 1 else "."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=DEFAULT_DIR,
        help=f"Folder containing .txt files; recursed into (default: {DEFAULT_DIR}).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Show this many largest files in the per-file breakdown (default: 10).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="List word counts for every file, not just the top N.",
    )
    args = parser.parse_args()

    folder: Path = args.folder
    if not folder.exists():
        print(f"Folder not found: {folder}")
        return 1
    if not folder.is_dir():
        print(f"Not a directory: {folder}")
        return 1

    per_file: list[tuple[str, int, int]] = []  # (rel_path_str, words, chars)
    per_subfolder: dict[str, dict[str, int]] = {}  # label -> {files,words,chars}
    total_words = 0
    total_chars = 0

    for path in sorted(folder.rglob("*.txt")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="replace")
        words = count_words(text)
        chars = len(text)
        rel = path.relative_to(folder)
        per_file.append((str(rel), words, chars))
        total_words += words
        total_chars += chars

        sub = _subfolder_label(rel)
        bucket = per_subfolder.setdefault(sub, {"files": 0, "words": 0, "chars": 0})
        bucket["files"] += 1
        bucket["words"] += words
        bucket["chars"] += chars

    if not per_file:
        print(f"No .txt files found in {folder} (recursive)")
        return 0

    # Per-file breakdown, largest first.
    per_file_sorted = sorted(per_file, key=lambda r: r[1], reverse=True)
    visible = per_file_sorted if args.all else per_file_sorted[: args.top]

    name_width = max(len(name) for name, _, _ in visible)
    name_width = min(name_width, 70)

    header_label = "all files" if args.all else f"top {len(visible)} by word count"
    print(f"\nPer-file ({header_label}):")
    print(f"  {'file'.ljust(name_width)}  {'words':>10}  {'chars':>10}")
    print(f"  {'-' * name_width}  {'-' * 10}  {'-' * 10}")
    for name, words, chars in visible:
        display = name if len(name) <= name_width else name[: name_width - 1] + "…"
        print(f"  {display.ljust(name_width)}  {words:>10,}  {chars:>10,}")

    # Per-subfolder breakdown.
    if len(per_subfolder) > 1 or "." not in per_subfolder:
        sub_width = max(len(s) for s in per_subfolder)
        sub_width = max(sub_width, len("subfolder"))
        print("\nPer-subfolder:")
        print(
            f"  {'subfolder'.ljust(sub_width)}  "
            f"{'files':>8}  {'words':>12}  {'chars':>12}"
        )
        print(f"  {'-' * sub_width}  {'-' * 8}  {'-' * 12}  {'-' * 12}")
        for sub in sorted(per_subfolder, key=lambda s: per_subfolder[s]["words"], reverse=True):
            stats = per_subfolder[sub]
            print(
                f"  {sub.ljust(sub_width)}  "
                f"{stats['files']:>8,}  {stats['words']:>12,}  {stats['chars']:>12,}"
            )

    avg_words = total_words / len(per_file) if per_file else 0
    print("\nSummary:")
    print(f"  folder       : {folder} (recursive)")
    print(f"  files        : {len(per_file):,}")
    print(f"  total words  : {total_words:,}")
    print(f"  total chars  : {total_chars:,}")
    print(f"  avg words/file: {avg_words:,.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
