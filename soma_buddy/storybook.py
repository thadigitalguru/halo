"""African Storybook collection: the approved book list and each story's text and licence from its viewer page.

python -m soma_buddy.storybook --languages 1079,1133 --output <stories.jsonl outside the repository>
python -m soma_buddy.storybook --repair <any.jsonl>   # undo double encoding in every string of every row, in place
"""

import argparse
import html
import http.client
import json
import logging
import re
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import ftfy

logger = logging.getLogger(__name__)

SITE = "https://africanstorybook.org"
BOOK_LIST_URL = f"{SITE}/lists/booklist.approved.php"
VIEWER_URL = SITE + "/newviewer/index.php?id={id}"
# Seconds between page requests; the site is a non-profit library, so the crawl stays slow.
REQUEST_INTERVAL_S = 1.0
LANGUAGE_CODES = {"1079": "sw", "1133": "en"}
CC_LICENCE = re.compile(r"Creative Commons:?\s*(Attribution[^<\n]*)", re.I)
RECORD = re.compile(r"bookItemsAppr\.push\((\{.*?\})\);", re.S)
FIELD = re.compile(r'(\w+):"((?:[^"\\]|\\.)*)"')
# UTF-8 read as cp1252 and encoded again: "â€" opens a curly quote, dash or ellipsis, and "Â" or "Ã" followed by a
# byte from U+0080-U+00BF or by white space is a broken accent or space. A lone "Â" before a letter is genuine
# ("!Âu", a Khoekhoe name).
MOJIBAKE = re.compile("â€|[ÂÃ][\u0080-\u00bf]|Â(?=\\s)|Â$")


def repair_text(text: str) -> str:
    """Undo double encoding in text MOJIBAKE flags, keeping curly quotes curly; other text is returned unchanged."""
    if not MOJIBAKE.search(text):
        return text
    fixed = ftfy.fix_text(text, uncurl_quotes=False, normalization="NFC").replace("\u00a0", " ")
    # A broken non-breaking space whose second byte is gone leaves "Â" alone before white space.
    return re.sub(r"Â(?=\s|$)", "", fixed)


def repair_row(value):
    """repair_text applied to every string inside a JSON value."""
    if isinstance(value, str):
        return repair_text(value)
    if isinstance(value, list):
        return [repair_row(v) for v in value]
    if isinstance(value, dict):
        return {k: repair_row(v) for k, v in value.items()}
    return value


def _text(fragment: str) -> str:
    fragment = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.I)
    # The site double-encodes some text; see MOJIBAKE.
    fragment = repair_text(html.unescape(fragment)).replace("\u00a0", " ")
    lines = (re.sub(r"<[^>]+>", "", line).strip() for line in fragment.split("\n"))
    return "\n".join(line for line in lines if line)


def parse_book_list(js: str) -> list[dict]:
    """The approved list's records as dicts of their string fields (id, title, lang, level, ...)."""
    return [{k: html.unescape(v) for k, v in FIELD.findall(record)} for record in RECORD.findall(js)]


def parse_story(page: str) -> dict:
    """Title, page texts and back-cover credits of one viewer page; raises ValueError when a part is missing."""
    title = re.search(r'class="cover-title\s*">(.*?)</div>', page, re.S)
    pages = [_text(p) for p in re.findall(r'<p class="single-text\s*">(.*?)</p>', page, re.S)]
    credits = re.search(r'class="bookcover_author">(.*?)</div>', page, re.S)
    copyright_block = re.search(r'class="backcover_copyright">(.*?)</div>', page, re.S)
    licence = CC_LICENCE.search(copyright_block.group(1)) if copyright_block else None
    if not (title and pages and credits and licence):
        raise ValueError("viewer page lacks a title, page text, credits or a Creative Commons licence line")
    roles = dict(re.findall(r'backcover_bold">\s*([\w ]+?)\s*-\s*</span>\s*([^<]*)', credits.group(1)))
    return {
        "title": _text(title.group(1)),
        "pages": [p for p in pages if p],
        "licence": f"CC {licence.group(1).strip()}",
        "licence_raw": next(line for line in _text(copyright_block.group(1)).splitlines() if CC_LICENCE.search(line)),
        "copyright": _text(copyright_block.group(1)).splitlines()[0],
        "credits": {role.lower(): " ".join(name.split()) for role, name in roles.items()},
    }


def _fetch(url: str, waits: tuple[float, ...] = (5, 20, 60)) -> str:
    """The page's text; a dropped connection or a cut-off read is retried after each wait in turn, then raised."""
    request = urllib.request.Request(url, headers={"User-Agent": "soma-buddy-research-crawler"})
    for wait in (*waits, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException) as error:
            if wait is None:
                raise
            logger.warning("retrying %s in %ss: %r", url, wait, error)
            time.sleep(wait)
    raise AssertionError("unreachable")


def collect(language_codes: list[str], output: Path) -> None:
    """Append one JSON line per story; stories already in the output are skipped, so a rerun resumes."""
    done = {json.loads(line)["id"] for line in output.read_text().splitlines()} if output.exists() else set()
    listed = [b for b in parse_book_list(_fetch(BOOK_LIST_URL)) if b.get("lang") in language_codes]
    # In the order the languages were given, so the first language is complete first.
    books = sorted(listed, key=lambda b: language_codes.index(b["lang"]))
    logger.info("%d approved books in %s, %d already collected", len(books), language_codes, len(done))
    with output.open("a") as sink:
        for book in books:
            if book["id"] in done:
                continue
            url = VIEWER_URL.format(id=book["id"])
            time.sleep(REQUEST_INTERVAL_S)
            try:
                story = parse_story(_fetch(url))
            except (ValueError, OSError, http.client.HTTPException) as error:
                logger.warning("skipping %s: %s", url, error)
                continue
            row = {
                "id": book["id"], "language": LANGUAGE_CODES[book["lang"]], "asb_level": book.get("level"),
                "url": url, "retrieved": datetime.now(UTC).isoformat(timespec="seconds"), **story,
            }  # fmt: skip
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()


def is_kept(row: dict) -> bool:
    """CC BY stories only: a NonCommercial or NoDerivatives licence keeps a story out of every set."""
    return not re.search(r"Non[ -]?Commercial|No[ -]?Deriv", row["licence_raw"], re.I)


def build_attribution(rows: list[dict]) -> str:
    """The dataset card's attribution list, one line per kept story; raises KeyError on a row without its raw
    licence line, which only a crawl of the story's own page records."""
    lines = ["| Story | Author | Translation | Illustration | Language | Licence (as the page states it) | Retrieved (UTC) |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for row in sorted((r for r in rows if is_kept(r)), key=lambda r: (r["language"], r["title"].lower())):
        credits = row["credits"]
        lines.append(
            f"| [{row['title']}]({row['url']}) | {credits.get('author', '')} | {credits.get('translation', '')} "
            f"| {credits.get('illustration', '')} | {row['language']} | {row['licence_raw']} | {row['retrieved']} |"
        )
    return "\n".join(lines) + "\n"


def licence_report(rows: list[dict], examples: int = 3) -> dict:
    """Kept and excluded counts per language, with example page URLs and the raw licence lines of exclusions."""
    report: dict = {}
    for row in rows:
        side = "kept" if is_kept(row) else "excluded"
        entry = report.setdefault(row["language"], {}).setdefault(side, {"count": 0, "examples": []})
        entry["count"] += 1
        if len(entry["examples"]) < examples:
            entry["examples"].append({"url": row["url"], "licence_raw": row["licence_raw"]})
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--languages", default=",".join(LANGUAGE_CODES), help="African Storybook language codes")
    parser.add_argument("--output", type=Path, help="the stories JSONL, written or read")
    parser.add_argument("--attribution", type=Path, help="write the attribution table and licence report here")
    parser.add_argument("--repair", type=Path, help="a JSONL file to repair in place")
    args = parser.parse_args()
    if args.repair:
        rows = [json.loads(line) for line in args.repair.read_text(encoding="utf-8").splitlines() if line.strip()]
        repaired = [repair_row(row) for row in rows]
        args.repair.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in repaired), encoding="utf-8")
        logger.info("repaired %d of %d rows in %s", sum(a != b for a, b in zip(rows, repaired, strict=True)), len(rows),
                    args.repair)  # fmt: skip
        return
    if args.output is None:
        parser.error("--output is required unless --repair is given")
    if args.attribution:
        rows = [json.loads(line) for line in args.output.read_text().splitlines()]
        args.attribution.write_text(build_attribution(rows))
        report = licence_report(rows)
        args.attribution.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        logger.info("licence report: %s", json.dumps(report, ensure_ascii=False))
        return
    collect(args.languages.split(","), args.output)


if __name__ == "__main__":
    main()
