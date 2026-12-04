"""Language ID of a text against the other eval language, by lingua restricted to English and Kiswahili (over all
languages, short Kiswahili questions come back as Bosnian or Latin)."""

from lingua import Language, LanguageDetectorBuilder

LANGUAGES = {"en": Language.ENGLISH, "sw": Language.SWAHILI}
# Below this probability of its stated language, against the other one, a text counts as the other language.
LANGUAGE_FLOOR = 0.5

_detector = LanguageDetectorBuilder.from_languages(*LANGUAGES.values()).build()


def language_id(text: str, language: str) -> dict:
    """The probability of ``language`` against the other eval language, and whether it reaches LANGUAGE_FLOOR."""
    values = {c.language: c.value for c in _detector.compute_language_confidence_values(text)}
    probability = values.get(LANGUAGES[language], 0.0)
    return {"probability": round(probability, 3), "ok": probability >= LANGUAGE_FLOOR}
