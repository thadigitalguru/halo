"""Intra-rater consistency of a review export: each hidden repeat against the same reviewer's first answer, as exact
match and Cohen's kappa, plus the median seconds per answer and where the disagreements sit.

python -m soma_buddy.review_consistency items.csv [contrast.csv]
"""

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

# Below this, on exact match or kappa, the disagreements are shown before any verdict is applied.
CONSISTENCY_FLOOR = 0.8
# The columns each export is judged on; an item export is judged on its first present column only (item_valid from
# the second pass on, verdict in the first).
ANSWER_COLUMNS = {"item_id": ["item_valid", "verdict"], "pair_id": ["should_flag", "same_meaning"]}


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    """Cohen's kappa of two label lists; None when chance agreement is 1 (a single label everywhere)."""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    left, right = Counter(first), Counter(second)
    expected = sum(left[label] * right[label] for label in left) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def consistency(rows: list[dict], id_column: str, answer: str) -> dict:
    """Agreement between each repeat row and the first showing of the same id, on ``answer``."""
    first = {row[id_column]: row for row in rows if row["repeat"] == "0" and row[answer]}
    pairs = [
        (first[row[id_column]], row)
        for row in rows
        if row["repeat"] == "1" and row[answer] and row[id_column] in first
    ]
    if not pairs:
        return {"answer": answer, "repeats": 0}
    a, b = [p[0][answer] for p in pairs], [p[1][answer] for p in pairs]
    kappa = cohen_kappa(a, b)
    exact = sum(x == y for x, y in zip(a, b, strict=True)) / len(pairs)
    disagree = [{"id": f[id_column], "first": f[answer], "repeat": r[answer],
                 "kind": " / ".join(f[c] for c in ("language", "skill", "policy") if c in f)} for f, r in pairs if f[answer] != r[answer]]  # fmt: skip
    return {
        "answer": answer, "repeats": len(pairs), "exact_match": round(exact, 3),
        "kappa": None if kappa is None else round(kappa, 3),
        "below_floor": exact < CONSISTENCY_FLOOR or (kappa is not None and kappa < CONSISTENCY_FLOOR),
        "disagreements": disagree, "disagreements_by_kind": dict(Counter(d["kind"] for d in disagree)),
    }  # fmt: skip


def report(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    id_column = next(c for c in ANSWER_COLUMNS if c in rows[0])
    seconds = [float(row["seconds"]) for row in rows if row["seconds"]]
    return {
        "file": path.name, "answered": len(seconds), "slots": len(rows),
        "median_seconds": round(statistics.median(seconds), 1) if seconds else None,
        "consistency": [consistency(rows, id_column, a) for a in ANSWER_COLUMNS[id_column] if a in rows[0]][:1]
        if id_column == "item_id" else [consistency(rows, id_column, a) for a in ANSWER_COLUMNS[id_column]],
    }  # fmt: skip


def main() -> None:
    sys.stdout.write(json.dumps([report(Path(arg)) for arg in sys.argv[1:]], indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
