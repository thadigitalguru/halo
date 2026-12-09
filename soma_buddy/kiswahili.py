"""Kiswahili syllables as the Tusome Class 1 and 2 books split them: syllabify writes the gold split, and
accepted_splits adds the other splits those books print (ACCEPTED_SPLITS per pattern, ACCEPTED_WORD_SPLITS per word),
read by the eval checker, the RL reward and training keys. A syllable is one onset (a consonant, digraph or prenasal
pair, an optional glide) and one vowel; m/n before a consonant stands alone unless it is the prenasal onset of a word
with two or more vowels after it, and any other consonant with no vowel of its own stands alone too (da-k-ta-ri, ra-i-s)."""

import re
from collections.abc import Callable
from typing import NamedTuple

VOWELS = frozenset("aeiou")
# Longest first, so "ng'" wins over "ng" and "ng" over "n".
CONSONANT_UNITS = ("ng'", "ch", "sh", "ny", "ng", "dh", "th", "gh")
GLIDES = frozenset("wy")
PRENASAL_PARTNERS = {"m": frozenset("b"), "n": frozenset("djz")}
APOSTROPHES = "’‘`´"


def normalize(word: str) -> str:
    """Lower-case, with every apostrophe variant written as "'"; raises ValueError on characters outside Kiswahili."""
    text = word.strip().lower()
    for mark in APOSTROPHES:
        text = text.replace(mark, "'")
    if not text or not re.fullmatch(r"[a-z']+", text) or not any(ch in VOWELS for ch in text):
        raise ValueError(f"not a Kiswahili word: {word!r}")
    return text


def _units(word: str) -> list[str]:
    units, i = [], 0
    while i < len(word):
        unit = next((u for u in CONSONANT_UNITS if word.startswith(u, i)), word[i])
        units.append(unit)
        i += len(unit)
    return units


def _is_syllabic_nasal(units: list[str], i: int) -> bool:
    unit = units[i]
    if unit not in PRENASAL_PARTNERS or i + 1 >= len(units):
        return False
    nxt = units[i + 1]
    if nxt in VOWELS or nxt in GLIDES:
        return False
    if nxt[0] not in PRENASAL_PARTNERS[unit] or nxt in CONSONANT_UNITS:
        return True
    # A prenasal pair (mb, nd, nj, nz; ng is already one unit) is an onset, unless the word is the nasal plus a
    # one-vowel stem (mbwa, nzi): then the nasal carries the stress and is its own syllable.
    rest = units[i + 1 :]
    return i == 0 and sum(u in VOWELS for u in rest) == 1


def _onset_start(onset: list[str]) -> int:
    """Index where the onset that joins the vowel begins: its last consonant, a glide after it, and a nasal before it
    that makes a prenasal pair; every consonant before that stands alone."""
    start = len(onset) - 1
    if start > 0 and onset[start] in GLIDES:
        start -= 1
    if (
        start > 0
        and onset[start][0] in PRENASAL_PARTNERS.get(onset[start - 1], ())
        and onset[start] not in CONSONANT_UNITS
    ):
        start -= 1
    return start


def _syllables(units: list[str]) -> tuple[list[str], list[str]]:
    """(syllables, the consonants left after the last vowel)."""
    syllables, onset = [], []
    for i, unit in enumerate(units):
        if unit in VOWELS:
            start = _onset_start(onset) if onset else 0
            syllables += [*onset[:start], "".join(onset[start:]) + unit]
            onset = []
        elif not onset and _is_syllabic_nasal(units, i):
            syllables.append(unit)
        else:
            onset.append(unit)
    return syllables, onset


def syllabify(word: str) -> list[str]:
    """Split a Kiswahili word into syllables; raises ValueError on a non-word."""
    syllables, dangling = _syllables(_units(normalize(word)))
    return syllables + dangling


def _joined_doubled_vowel(split: list[str], syllable: str) -> list[str] | None:
    if syllable in VOWELS and split and split[-1][-1] == syllable:
        return [*split[:-1], split[-1] + syllable]
    return None


BOOK_FORM_MIN = 3


class SplitPattern(NamedTuple):
    """A pattern the books print two ways: syllabify writes the first form, and the second also passes. A pattern is
    tabled only where the books print at least BOOK_FORM_MIN words in each form; a form printed for fewer words is
    accepted for those words alone, in ACCEPTED_WORD_SPLITS."""

    name: str
    written: str
    also_accepted: str
    printed: str
    variant: Callable[[list[str], str], list[str] | None]


ACCEPTED_SPLITS = (
    SplitPattern(
        "doubled vowel", "ma-ka-a", "ma-kaa",
        "split, 27 words: makaa ma-ka-a and mkuu m-ku-u, Class 1 guide p. 27, bidhaa bi-dha-a, Class 1 guide p. 87, "
        "maandazi ma-a-nda-zi, Class 1 guide p. 112; joined, 10 words: kadhaa ka-dhaa, Class 1 guide p. 157, "
        "mguu m-guu, Class 1 guide p. 115, makaa ma-kaa, pupil's book p. 88, ukoo u-koo, pupil's book p. 26",
        _joined_doubled_vowel,
    ),
)  # fmt: skip


# A second split the books print for fewer than BOOK_FORM_MIN words of its pattern: accepted for that word alone.
ACCEPTED_WORD_SPLITS = {
    "kusinzia": (("ku", "si", "n", "zi", "a"), "pupil's book p. 13; the prenasal pair is one onset in 58 other words"),
    "eropleni": (("e", "ro", "ple", "ni"), "pupil's book p. 101; the cluster is parted in 24 other words"),
    "kiislamu": (("ki", "i", "sla", "mu"), "pupil's book p. 126; the cluster is parted in 24 other words"),
}


def accepted_splits(syllables: list[str]) -> list[list[str]]:
    """syllabify's split, every variant ACCEPTED_SPLITS allows in any combination (ma-ka-a or ma-kaa), and the
    word's own entry in ACCEPTED_WORD_SPLITS."""
    splits = [[]]
    for syllable in syllables:
        grown = [[*split, syllable] for split in splits]
        for pattern in ACCEPTED_SPLITS:
            grown += [form for split in splits if (form := pattern.variant(split, syllable))]
        splits = grown
    word_split = ACCEPTED_WORD_SPLITS.get("".join(syllables))
    return splits + [list(word_split[0])] if word_split else splits


def has_consonant_cluster(word: str) -> bool:
    """True when a consonant other than a syllabic m/n stands alone, as in loanwords (da-k-ta-ri, ra-i-s) and in typos
    whose w or y comes before a consonant (wnagu), or when the word ends in a consonant (ra-i-s, a name like Adam)."""
    syllables, dangling = _syllables(_units(normalize(word)))
    return bool(dangling) or any(
        s not in VOWELS and s not in PRENASAL_PARTNERS and _units(s) == [s] for s in syllables
    )
