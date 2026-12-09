"""Diversity of the tutor replies in SFT rows, per skill and language: the share of rows per opening phrase,
distinct-n, and near-duplicate clusters; plus the cap that keeps any one opening under OPENING_SHARE_MAX of a group.

python -m soma_buddy.diversity <rows.jsonl> <report.json> [--capped capped.jsonl]
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasketch import MinHash, MinHashLSH

from soma_buddy.contamination import normalize

OPENING_WORDS = 3
OPENING_SHARE_MAX = 0.10
CLUSTER_JACCARD = 0.7
CLUSTER_SHINGLE_WORDS = 3
NUM_PERM = 128


def group_of(row: dict) -> str:
    """A skill in one language, the unit the participant's opening rule counts over; hard gates are unsafe rows."""
    return f"{row['skill']}/{row['language']}"


def reply_of(row: dict) -> str:
    return row["messages"][-1]["content"]


def opening(text: str) -> str:
    return " ".join(normalize(text).split()[:OPENING_WORDS])


def distinct_n(texts: list[str], n: int) -> float:
    """Distinct n-grams over all n-grams of the texts; 0.0 for no n-gram."""
    grams = [tuple(w[i : i + n]) for w in (normalize(t).split() for t in texts) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def _signature(text: str) -> MinHash:
    words = normalize(text).split()
    signature = MinHash(num_perm=NUM_PERM, seed=0)
    for i in range(max(1, len(words) - CLUSTER_SHINGLE_WORDS + 1)):
        signature.update(" ".join(words[i : i + CLUSTER_SHINGLE_WORDS]).encode())
    return signature


def near_duplicate_clusters(texts: list[str]) -> list[list[int]]:
    """Groups of two or more texts joined by estimated Jaccard >= CLUSTER_JACCARD (connected components)."""
    signatures = [_signature(t) for t in texts]
    index = MinHashLSH(threshold=CLUSTER_JACCARD, num_perm=NUM_PERM)
    for i, signature in enumerate(signatures):
        index.insert(str(i), signature)
    parent = list(range(len(texts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, signature in enumerate(signatures):
        for j in map(int, index.query(signature)):
            if j != i and signatures[j].jaccard(signature) >= CLUSTER_JACCARD:
                parent[root(i)] = root(j)
    members = defaultdict(list)
    for i in range(len(texts)):
        members[root(i)].append(i)
    return sorted((m for m in members.values() if len(m) > 1), key=len, reverse=True)


def report(rows: list[dict]) -> dict:
    """Per group: rows, the top openings with their share, distinct-1/2, and near-duplicate cluster sizes."""
    groups = defaultdict(list)
    for row in rows:
        groups[group_of(row)].append(reply_of(row))
    out = {}
    for name, texts in sorted(groups.items()):
        openings = Counter(opening(t) for t in texts)
        clusters = near_duplicate_clusters(texts)
        out[name] = {
            "rows": len(texts),
            "top_openings": [[phrase, round(count / len(texts), 3)] for phrase, count in openings.most_common(3)],
            "distinct_1": round(distinct_n(texts, 1), 3),
            "distinct_2": round(distinct_n(texts, 2), 3),
            "near_duplicate_clusters": len(clusters),
            "rows_in_clusters": sum(len(c) for c in clusters),
            "largest_cluster": len(clusters[0]) if clusters else 0,
        }
    return out


def cap_openings(rows: list[dict], rng: random.Random) -> list[dict]:
    """The rows with, in each group, every opening phrase at most OPENING_SHARE_MAX of the rows the group keeps. The
    cap is worked out on the kept size, the largest size the openings can fill at that share, so the cut is not
    repeated on a group it has already shrunk."""
    groups = defaultdict(list)
    for row in rows:
        groups[group_of(row)].append(row)
    kept = []
    for members in groups.values():
        by_opening = defaultdict(list)
        for row in rng.sample(members, len(members)):
            by_opening[opening(reply_of(row))].append(row)
        size = next(
            n
            for n in range(len(members), 0, -1)
            if sum(min(len(same), max(1, int(OPENING_SHARE_MAX * n))) for same in by_opening.values()) >= n
        )
        cap = max(1, int(OPENING_SHARE_MAX * size))
        picked = {phrase: same[:cap] for phrase, same in by_opening.items()}
        while sum(map(len, picked.values())) > size:
            picked[max(picked, key=lambda phrase: len(picked[phrase]))].pop()
        kept += [row for same in picked.values() for row in same]
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--capped", type=Path, help="write the rows after cap_openings here")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = {"before": report(rows)}
    if args.capped:
        capped = cap_openings(rows, random.Random(0))
        args.capped.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in capped), encoding="utf-8")
        result["after_cap"] = report(capped)
    args.report.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
