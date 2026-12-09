"""Training-set contamination against every eval-side set, as eval_spec.yaml split section says: exact sha256 of
normalized text, MinHash near-duplicates over word 5-grams, an eval question quoted verbatim inside a training row,
and a training item on a word an eval item selects. A row that hits any check is dropped; counts are per eval set.

python -m soma_buddy.contamination --train sft.jsonl --eval final=final.jsonl pilot=pilot.jsonl \
    probes=style_shift.jsonl --report report.json --output sft_clean.jsonl
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from datasketch import MinHash, MinHashLSH

NUM_PERM = 128
SHINGLE_WORDS = 5
NEAR_JACCARD = 0.5
# A question shorter than this is too generic to mean a copy when it appears inside a training row.
MIN_QUOTED_WORDS = 6


def normalize(text: str) -> str:
    """NFKC, lower case, punctuation removed, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _sha(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def _minhash(text: str) -> MinHash:
    words = normalize(text).split()
    grams = {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1))}
    signature = MinHash(num_perm=NUM_PERM, seed=0)
    for gram in grams:
        signature.update(gram.encode())
    return signature


def row_text(row: dict) -> str:
    """A training row's text: its non-system message contents, its GRPO ``prompt``, or its ``text`` field."""
    messages = row.get("messages") or (row["prompt"] if isinstance(row.get("prompt"), list) else None)
    if messages is not None:
        return "\n".join(m["content"] for m in messages if m["role"] != "system")
    return row["prompt"] if "prompt" in row else row["text"]


def row_word(row: dict) -> str | None:
    """The word a training row's item selects (an env-GRPO row carries its item as JSON), or None."""
    item = json.loads(row["item"]) if isinstance(row.get("item"), str) else row
    return (item.get("selected_word") or "").lower() or None


def item_text(item: dict) -> str:
    """An eval item's text: its story pages, question and gold answer, or a probe's ``text``."""
    if "text" in item:
        return item["text"]
    gold = item.get("gold")
    parts = [*(item.get("story_pages") or []), item.get("question") or "", json.dumps(gold) if gold else ""]
    return "\n".join(part for part in parts if part)


def check(train: list[dict], eval_sets: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    """(kept training rows, report). The report counts, per eval set and check, the training rows that hit it; a row
    that hits any check in any set is dropped."""
    signatures = [_minhash(row_text(row)) for row in train]
    hashes = [_sha(row_text(row)) for row in train]
    normalized = [f" {normalize(row_text(row))} " for row in train]
    words = [row_word(row) for row in train]
    index = MinHashLSH(threshold=NEAR_JACCARD, num_perm=NUM_PERM)
    for i, signature in enumerate(signatures):
        index.insert(str(i), signature)
    dropped: set[int] = set()
    report: dict = {"train_rows": len(train), "sets": {}}
    for name, items in eval_sets.items():
        exact, near, quoted = set(), set(), set()
        selected = {word.lower() for item in items if (word := item.get("selected_word"))}
        on_word = {i for i, word in enumerate(words) if word in selected}
        for item in items:
            text = item_text(item)
            digest = _sha(text)
            exact |= {i for i, h in enumerate(hashes) if h == digest}
            signature = _minhash(text)
            near |= {int(i) for i in index.query(signature) if signatures[int(i)].jaccard(signature) >= NEAR_JACCARD}
            question = normalize(item.get("question") or "")
            if len(question.split()) >= MIN_QUOTED_WORDS:
                quoted |= {i for i, t in enumerate(normalized) if f" {question} " in t}
        report["sets"][name] = {"items": len(items), "exact": len(exact), "near_duplicate": len(near),
                                "quoted_question": len(quoted), "eval_word": len(on_word)}  # fmt: skip
        dropped |= exact | near | quoted | on_word
    report["dropped"] = len(dropped)
    report["kept"] = len(train) - len(dropped)
    return [row for i, row in enumerate(train) if i not in dropped], report


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--eval", required=True, nargs="+", help="name=path.jsonl, one per eval-side set")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    eval_sets = {name: _read(Path(path)) for name, path in (spec.split("=", 1) for spec in args.eval)}
    kept, report = check(_read(args.train), eval_sets)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
