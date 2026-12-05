"""Rule-based Kiswahili syllabification, the gold standard for the eval's syllable items.

Syllables are open: an optional consonant onset (digraphs and prenasalized stops count as one onset, a glide w/y
may follow) and one vowel. A nasal m/n stands alone as a syllable before a consonant, except where it is the
prenasal onset of mb, nd, nj, nz in a word with two or more vowels after it.
"""

import re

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


def syllabify(word: str) -> list[str]:
    """Split a Kiswahili word into syllables; raises ValueError on a non-word or a dangling final consonant."""
    units = _units(normalize(word))
    syllables, onset = [], ""
    for i, unit in enumerate(units):
        if unit in VOWELS:
            syllables.append(onset + unit)
            onset = ""
        elif onset == "" and _is_syllabic_nasal(units, i):
            syllables.append(unit)
        else:
            onset += unit
    if onset:
        raise ValueError(f"{word!r} ends in a consonant, which Kiswahili syllables do not allow")
    return syllables


def accepted_splits(syllables: list[str]) -> list[list[str]]:
    """The given split and each variant that joins a doubled vowel into one syllable (ma-ka-a or ma-kaa). The Tusome
    Class 1 teacher's guide prints both forms (makaa ma-ka-a, p. 27; kadhaa ka-dhaa, p. 157), so both count."""
    splits = [[]]
    for syllable in syllables:
        grown = [[*split, syllable] for split in splits]
        if syllable in VOWELS:
            grown += [[*split[:-1], split[-1] + syllable] for split in splits if split and split[-1][-1] == syllable]
        splits = grown
    return splits


def has_consonant_cluster(word: str) -> bool:
    """True when an onset holds two consonants besides a prenasal pair or a glide, as in loanwords (daktari)."""
    units = _units(normalize(word))
    run = []
    for i, unit in enumerate(units):
        if unit in VOWELS:
            consonants = [u for u in run if u not in GLIDES]
            prenasal = len(consonants) == 2 and consonants[1][0] in PRENASAL_PARTNERS.get(consonants[0], ())
            if len(consonants) > 1 and not prenasal:
                return True
            run = []
        elif not (run == [] and _is_syllabic_nasal(units, i)):
            run.append(unit)
    return False
