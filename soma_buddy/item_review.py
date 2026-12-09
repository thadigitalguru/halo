"""The participant's item review applied to an item file: eval_spec.yaml's item_review rule. Every item carries a
verdict; an ambiguous or wrong item with no fix is dropped; a fix is applied from a fixes file and the item waits for
re-review; the reviewed set is written only when nothing waits.

python -m soma_buddy.item_review --items pilot.jsonl --review soma_buddy/review/items_review.csv \
    [--fixes fixes.json] [--rereview rereview.csv] --output pilot_reviewed.jsonl
"""

import argparse
import csv
import json
import sys
from pathlib import Path

VERDICTS = ("correct", "ambiguous", "wrong")


def read_verdicts(path: Path) -> dict[str, dict]:
    """item_id -> {verdict, fix} from a review sheet or the review page's export, whose hidden-repeat rows (repeat
    1) are skipped: the first showing counts. Raises ValueError on a blank or unknown verdict."""
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = {row["item_id"]: {"verdict": row["verdict"].strip().lower(), "fix": row["fix"].strip()}
                for row in csv.DictReader(fh) if row.get("repeat", "0") != "1"}  # fmt: skip
    bad = sorted(item_id for item_id, row in rows.items() if row["verdict"] not in VERDICTS)
    if bad:
        raise ValueError(f"{len(bad)} items have no verdict among {VERDICTS}: {bad[:10]}")
    return rows


def apply_review(
    items: list[dict], verdicts: dict[str, dict], fixes: dict[str, dict | str], rereview: dict[str, dict] | None = None
) -> tuple[list[dict], list[str], list[str]]:
    """(kept items, dropped ids, ids waiting for re-review). A row with a fix needs an entry in ``fixes``: the
    string "drop", or the item fields to replace. A fixed item is kept only once ``rereview`` marks it correct;
    re-review marking it anything else drops it. Raises ValueError when the sheet and the items disagree or a fix
    has no entry."""
    ids = [item["id"] for item in items]
    if set(ids) != set(verdicts):
        raise ValueError(f"sheet and items differ: {sorted(set(ids) ^ set(verdicts))[:10]}")
    unfixed = sorted(i for i, row in verdicts.items() if row["fix"] and i not in fixes)
    if unfixed:
        raise ValueError(f"{len(unfixed)} fixes have no entry in the fixes file: {unfixed[:10]}")
    rereview = rereview or {}
    kept, dropped, waiting = [], [], []
    for item in items:
        row, fix = verdicts[item["id"]], fixes.get(item["id"])
        if fix == "drop" or (row["verdict"] != "correct" and fix is None):
            dropped.append(item["id"])
        elif fix is None:
            kept.append(item)
        elif item["id"] not in rereview:
            waiting.append(item["id"])
        elif rereview[item["id"]]["verdict"] == "correct":
            unknown = set(fix) - set(item)
            if unknown:
                raise ValueError(f"fix for {item['id']} names fields the item lacks: {sorted(unknown)}")
            kept.append({**item, **fix, "review": "fixed and re-reviewed"})
        else:
            dropped.append(item["id"])
    return kept, dropped, waiting


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--fixes", type=Path, help="JSON: item_id -> 'drop' or the fields to replace")
    parser.add_argument("--rereview", type=Path, help="a review sheet of the fixed items only")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text().splitlines()]
    fixes = json.loads(args.fixes.read_text()) if args.fixes else {}
    rereview = read_verdicts(args.rereview) if args.rereview else None
    kept, dropped, waiting = apply_review(items, read_verdicts(args.review), fixes, rereview)
    sys.stdout.write(
        json.dumps({"kept": len(kept), "dropped": dropped, "waiting_for_rereview": waiting}, indent=2) + "\n"
    )
    if waiting:
        raise SystemExit(f"{len(waiting)} fixed items wait for re-review; nothing written")
    args.output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in kept))


if __name__ == "__main__":
    main()
