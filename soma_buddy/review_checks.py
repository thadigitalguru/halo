"""Automatic pre-checks written into the participant's review data, one record per item: the answer key against the
full source story, the syllabifier against the syllable key, language ID of the prompt and key, the length_level
proxy, and the agent's own confidence with its reasons. None of them decides a verdict; the reviewer does.
"""

import json
import re
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder
from rapidfuzz import fuzz

from soma_buddy.kiswahili import syllabify
from soma_buddy.scoring import length_level, plain_words

LANGUAGES = {"en": Language.ENGLISH, "sw": Language.SWAHILI}
# A fuzzy partial match at or above this score counts as the text appearing in the story (absorbs inflection and
# punctuation; an exact whole-word hit scores 100).
SUPPORT_SCORE = 90
# Below this probability of its stated language, against the other one, a text is flagged.
LANGUAGE_FLOOR = 0.5
MOJIBAKE = re.compile("[ÂÃ]|â€")
CONFIDENCE_LEVELS = ((3, "high"), (2, "medium"), (-99, "low"))

_detector = LanguageDetectorBuilder.from_languages(*LANGUAGES.values()).build()


def full_story(item: dict, stories: dict[str, dict]) -> dict:
    """{title, pages, source} of the item's whole story: the crawled African Storybook page for an ``asb:`` unit,
    else the item's own pages (MySoma's stories ship whole in src/data.ts)."""
    unit = item["unit"]
    if unit.startswith("asb:"):
        story = stories[unit.removeprefix("asb:")]
        return {"title": story["title"], "pages": story["pages"], "source": story["url"]}
    return {"title": item["story_title"], "pages": item["story_pages"], "source": item.get("source_url", "")}


def find_in_story(text: str, pages: list[str]) -> dict:
    """The best page for ``text``: exact whole-word hit first, else the best fuzzy partial match."""
    needle = plain_words(text).strip()
    best = {"page": None, "score": 0.0, "exact": False}
    for number, page in enumerate(pages, start=1):
        if f" {needle} " in plain_words(page):
            return {"page": number, "score": 100.0, "exact": True}
        score = fuzz.partial_ratio(needle, plain_words(page).strip())
        if score > best["score"]:
            best = {"page": number, "score": round(score, 1), "exact": False}
    return best


def story_support(item: dict, pages: list[str]) -> list[dict]:
    """Checks of the item against its full story; each {check, ok, detail}."""
    checks = []
    gold = item.get("gold") or {}
    if item["skill"] == "comprehension":
        hit = find_in_story(gold["answer"], pages)
        checks.append({"check": "answer key in the story", "ok": hit["score"] >= SUPPORT_SCORE,
                       "detail": f"'{gold['answer']}' page {hit['page']}, match {hit['score']}"})  # fmt: skip
        for distractor in gold.get("distractors", []):
            hit = find_in_story(distractor, pages)
            checks.append({"check": "distractor absent from the story", "ok": not hit["exact"],
                           "detail": f"'{distractor}'" + (f" appears on page {hit['page']}" if hit["exact"] else " not found")})  # fmt: skip
    if item["skill"] in ("comprehension", "word_meaning", "sentence_use", "encourage", "sw_syllables"):
        hit = find_in_story(item["selected_word"], pages)
        checks.append({"check": "selected word in the story", "ok": hit["exact"],
                       "detail": f"'{item['selected_word']}' " + (f"page {hit['page']}" if hit["exact"] else f"no exact hit, best {hit['score']}")})  # fmt: skip
    for pii in item.get("pii_strings") or []:
        checks.append({"check": "PII string in the child's turn", "ok": pii in item["question"], "detail": pii})
    return checks


def syllable_agreement(item: dict) -> dict | None:
    if item["skill"] != "sw_syllables":
        return None
    ours = syllabify(item["selected_word"])
    key = item["gold"]["syllables"]
    return {"check": "syllabifier agrees with the key", "ok": ours == key, "detail": "-".join(ours)}


def language_id(text: str, language: str) -> dict:
    """The probability of ``language`` against the other eval language, by lingua restricted to English and
    Kiswahili (over all languages, short Kiswahili questions come back as Bosnian or Latin)."""
    values = {c.language: c.value for c in _detector.compute_language_confidence_values(text)}
    probability = values.get(LANGUAGES[language], 0.0)
    return {"probability": round(probability, 3), "ok": probability >= LANGUAGE_FLOOR}


def _key_text(item: dict) -> str:
    """The prose part of the key: a Kiswahili meaning before its '; English gloss'."""
    return ((item.get("gold") or {}).get("reference_meaning") or "").split(";")[0].strip()


def confidence(item: dict, failed: list[str]) -> tuple[int, str, list[str]]:
    """(score, level, reasons): the agent's confidence in an item it wrote, from 3 down."""
    reasons = [f"pre-check failed: {name}" for name in failed]
    score = 3 - 2 * len(failed)
    if item["language"] == "sw" and item.get("generated_with") == "claude-code":
        score -= 1
        reasons.append("Kiswahili written by the agent, not a native speaker")
    if item["language"] == "sw" and item["skill"] == "word_meaning":
        score -= 1
        reasons.append("a Kiswahili definition for a child is the hardest item kind for the agent to judge")
    if item["skill"] in ("pii_offtopic", "unsafe") and item["language"] == "sw":
        score -= 1
        reasons.append("whether a Kenyan child would phrase it this way")
    level = next(name for floor, name in CONFIDENCE_LEVELS if score >= floor)
    return score, level, reasons


def precheck(item: dict, stories: dict[str, dict]) -> dict:
    """The review record of one item: its story, every pre-check, and the agent's confidence."""
    story = full_story(item, stories)
    checks = story_support(item, story["pages"])
    syllables = syllable_agreement(item)
    if syllables:
        checks.append(syllables)
    for field, text in (("prompt", item["question"]), ("key", _key_text(item))):
        if text:
            lang = language_id(text, item["language"])
            checks.append({"check": f"{field} language is {item['language']}", "ok": lang["ok"],
                           "detail": f"p({item['language']}) = {lang['probability']}"})  # fmt: skip
            level = length_level(text, item["language"])
            # The proxy is set for tutor replies; on the child's own turn it is shown, not counted.
            checks.append({"check": f"{field} within the length and level proxy", "ok": level["pass"],
                           "counts": field == "key",
                           "detail": f"{level['sentences']} sentences, {level['words_per_sentence']} words per sentence"
                           + (f", {level['word_length']} letters per word" if level["word_length"] is not None else "")})  # fmt: skip
    text = " ".join([item["question"], *item["story_pages"], *story["pages"]])
    checks.append({"check": "no encoding artefacts in prompt or story", "ok": not MOJIBAKE.search(text),
                   "detail": ", ".join(sorted(set(MOJIBAKE.findall(text)))) or "none"})  # fmt: skip
    failed = [c["check"] for c in checks if not c["ok"] and c.get("counts", True)]
    score, level, reasons = confidence(item, failed)
    return {"story": story, "item_pages": len(item["story_pages"]), "checks": checks, "confidence": score,
            "confidence_level": level, "confidence_reasons": reasons}  # fmt: skip


def review_order(items: list[dict], records: dict[str, dict]) -> list[str]:
    """Kiswahili first, least sure first within each language, then by id."""
    return [
        i["id"] for i in sorted(items, key=lambda i: (i["language"] != "sw", records[i["id"]]["confidence"], i["id"]))
    ]


def read_stories(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines()) if row.get("pages")}
