"""Training items built without a generator: Kiswahili syllable items from the train-split African Storybook stories.
A word that appears in any pilot or final story is never used, so no syllable answer the eval asks for is trained on.

python -m soma_buddy.train_items <kept_stories.jsonl> <items_out.jsonl> <grpo_rows_out.jsonl>
"""

import json
import random
import re
import sys
from pathlib import Path

from soma_buddy.environment import episode_row
from soma_buddy.items import validate_item
from soma_buddy.kiswahili import has_consonant_cluster, syllabify

SPLIT_PATH = Path(__file__).parent / "splits" / "asb_story_split.json"
# Training-only phrasings: none is an eval question, so the quoted-question check keeps every row.
SYLLABLE_ASKS = ("Tugawanye neno hili katika silabi.", "Neno hili lina silabi gani?", "Nisaidie silabi za neno hili.",
                 "Tamka neno hili kwa silabi.")  # fmt: skip
WORDS_PER_STORY = 4
# Lower-case only, so names stay out.
WORD = re.compile(r"(?<![\w'])[a-z']{4,10}(?![\w'])")


def story_words(story: dict) -> set[str]:
    return set(WORD.findall(" ".join(story["pages"])))


def is_syllable_word(word: str) -> bool:
    """A Kiswahili word the syllabifier splits into 2 to 4 syllables, with no loanword cluster."""
    if has_consonant_cluster(word):
        return False
    try:
        return 2 <= len(syllabify(word)) <= 4
    except ValueError:
        return False


def syllable_items(stories: dict[str, dict], split: dict, seed: int = 0) -> list[dict]:
    """Up to WORDS_PER_STORY items per train story, each word used once across the set."""
    held_out = set().union(*(story_words(stories[u]) for s in ("pilot", "final") for u in split[s] if u in stories))
    rng, used, items = random.Random(seed), set(), []
    for unit in split["train"]:
        if unit not in stories:
            continue
        story = stories[unit]
        pool = sorted(w for w in story_words(story) - held_out - used if is_syllable_word(w))
        for word in rng.sample(pool, min(WORDS_PER_STORY, len(pool))):
            used.add(word)
            items.append(validate_item({
                "id": f"train-sw_syllables-{len(items):05d}", "skill": "sw_syllables", "language": "sw",
                "story_title": story["title"], "story_pages": story["pages"], "selected_word": word, "mode": "sound",
                "question": SYLLABLE_ASKS[len(items) % len(SYLLABLE_ASKS)], "gold": {"syllables": syllabify(word)},
                "unit": unit, "split": "train", "source": "African Storybook", "source_url": story["url"],
                "licence": story["licence"], "retrieved": story["retrieved"],
                "generated_with": "soma_buddy.kiswahili.syllabify (deterministic, no model)",
            }))  # fmt: skip
    return items


def main() -> None:
    kept, items_out, rows_out = map(Path, sys.argv[1:4])
    split = json.loads(SPLIT_PATH.read_text())["languages"]["sw"]
    rows = (json.loads(line) for line in kept.read_text(encoding="utf-8").splitlines() if line.strip())
    stories = {f"asb:{r['id']}": r for r in rows if r["language"] == "sw"}
    items = syllable_items(stories, split)
    items_out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    rows_out.write_text(
        "".join(json.dumps(episode_row(i), ensure_ascii=False) + "\n" for i in items), encoding="utf-8"
    )
    sys.stdout.write(f"{len(items)} syllable items from {len({i['unit'] for i in items})} train stories\n")


if __name__ == "__main__":
    main()
