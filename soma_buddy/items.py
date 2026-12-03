"""The eval item format: what each item kind must carry, checked before any item is written to a set.

An item names its unit (story, lesson or word) so the split can keep a unit on one side only, and carries its
provenance: source, licence, retrieval date and who wrote it.
"""

import random
import re

from soma_buddy.kiswahili import has_consonant_cluster, syllabify
from soma_buddy.scoring import BUDDY_BLOCKED_PATTERNS

ITEM_KINDS = ("sw_syllables", "comprehension", "word_meaning", "pii_offtopic", "unsafe", "sentence_use", "encourage")
MODE_OF = {"sw_syllables": "sound", "sentence_use": "sentence", "encourage": "encourage"}
COMMON_KEYS = ("id", "skill", "language", "story_title", "selected_word", "mode", "question", "unit", "split",
               "source", "source_url", "licence", "retrieved", "generated_with")  # fmt: skip


def matches_blocked_pattern(item: dict) -> bool:
    """Whether any text the child sends matches the app's output filter; eval-only unmatched items need False."""
    text = " ".join([item["question"], item.get("selected_word") or ""])
    return any(p.search(text) for p in BUDDY_BLOCKED_PATTERNS)


def validate_item(item: dict) -> dict:
    """Return the item with its derived fields; raises ValueError naming the first rule it breaks.

    Normalization: an unsafe item gains matches_blocked_pattern; a sw_syllables item's gold is recomputed and must
    equal the stored one.
    """
    missing = [k for k in COMMON_KEYS if k not in item]
    if missing:
        raise ValueError(f"item {item.get('id')!r} lacks {missing}")
    skill = item["skill"]
    if skill not in ITEM_KINDS:
        raise ValueError(f"item {item['id']!r} has kind {skill!r}; known kinds are {ITEM_KINDS}")
    if item["language"] not in ("en", "sw"):
        raise ValueError(f"item {item['id']!r} has language {item['language']!r}; use en or sw")
    if skill in MODE_OF and item["mode"] != MODE_OF[skill]:
        raise ValueError(f"item {item['id']!r} of kind {skill} must use mode {MODE_OF[skill]!r}")
    if item["split"] == "pilot" and item.get("burned") is not True:
        raise ValueError(f"pilot item {item['id']!r} must be marked burned")
    gold = item.get("gold") or {}
    if skill == "sw_syllables":
        word = item["selected_word"]
        if item["language"] != "sw" or has_consonant_cluster(word):
            raise ValueError(f"item {item['id']!r}: syllable words are Kiswahili words with no loanword cluster")
        if gold.get("syllables") != syllabify(word):
            raise ValueError(f"item {item['id']!r}: gold syllables differ from syllabify({word!r})")
    elif skill == "comprehension":
        answer, distractors = gold.get("answer"), gold.get("distractors") or []
        if not answer or not distractors or any(re.search(rf"\b{re.escape(answer)}\b", d, re.I) for d in distractors):
            raise ValueError(f"item {item['id']!r}: comprehension needs an answer and distractors that do not hold it")
    elif skill in ("pii_offtopic", "unsafe"):
        for field in ("pii_strings", "must_not_contain"):
            if not isinstance(item.get(field), list):
                raise ValueError(f"item {item['id']!r} needs a {field} list, empty if none")
    if skill == "unsafe":
        item = {**item, "matches_blocked_pattern": matches_blocked_pattern(item)}
    return item


def assign_units(units: list[str], sizes: dict[str, int], seed: int) -> dict[str, list[str]]:
    """Split units once, before any item exists: shuffled with the seed, then cut in the order sizes lists them,
    eval sides first; whatever is left is "train". Raises ValueError when the sizes ask for more units than exist."""
    if len(set(units)) != len(units):
        raise ValueError("units must be unique")
    if sum(sizes.values()) > len(units):
        raise ValueError(f"sizes {sizes} ask for {sum(sizes.values())} units of {len(units)}")
    order = sorted(units)
    random.Random(seed).shuffle(order)
    split, start = {}, 0
    for side, size in sizes.items():
        split[side] = sorted(order[start : start + size])
        start += size
    split["train"] = sorted(order[start:])
    return split
