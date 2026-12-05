"""Hand-written cases for soma_buddy.kiswahili, grouped by the rule each one exercises."""

import pytest

from soma_buddy.kiswahili import (
    ACCEPTED_SPLITS,
    ACCEPTED_WORD_SPLITS,
    accepted_splits,
    has_consonant_cluster,
    syllabify,
)


def _split(word: str) -> str:
    return "-".join(syllabify(word))


@pytest.mark.parametrize(
    ("word", "gold"),
    [("kitabu", "ki-ta-bu"), ("mama", "ma-ma"), ("rafiki", "ra-fi-ki"), ("baba", "ba-ba")],
)
def test_plain_cv(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(
    ("word", "gold"),
    [("kiatu", "ki-a-tu"), ("taa", "ta-a"), ("mzee", "m-ze-e"), ("nguo", "ngu-o"), ("ua", "u-a")],
)
def test_every_vowel_is_a_syllable(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(
    ("word", "gold"),
    [
        ("mtoto", "m-to-to"),
        ("mti", "m-ti"),
        ("mkate", "m-ka-te"),
        ("mvua", "m-vu-a"),
        ("mnyama", "m-nya-ma"),
        ("mmea", "m-me-a"),
        ("hamna", "ha-m-na"),
        ("kumtaka", "ku-m-ta-ka"),
        ("nchi", "n-chi"),
        ("nne", "n-ne"),
    ],
)
def test_nasal_before_consonant_is_its_own_syllable(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(("word", "gold"), [("mbwa", "m-bwa"), ("nzi", "n-zi"), ("nje", "n-je")])
def test_nasal_before_one_vowel_stem_is_its_own_syllable(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(
    ("word", "gold"),
    [
        ("mbuzi", "mbu-zi"),
        ("ndege", "nde-ge"),
        ("ndizi", "ndi-zi"),
        ("nzuri", "nzu-ri"),
        ("njia", "nji-a"),
        ("simba", "si-mba"),
        ("kamba", "ka-mba"),
        ("kwenda", "kwe-nda"),
    ],
)
def test_prenasal_pair_is_an_onset(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(
    ("word", "gold"),
    [
        ("chakula", "cha-ku-la"),
        ("shule", "shu-le"),
        ("nyumba", "nyu-mba"),
        ("ngoma", "ngo-ma"),
        ("ng'ombe", "ng'o-mbe"),
        ("ng’ombe", "ng'o-mbe"),
        ("dhahabu", "dha-ha-bu"),
        ("thelathini", "the-la-thi-ni"),
        ("ghali", "gha-li"),
        ("kunywa", "ku-nywa"),
    ],
)
def test_digraphs_are_one_consonant(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize(
    ("word", "gold"),
    [("mwalimu", "mwa-li-mu"), ("kwa", "kwa"), ("mbwa", "m-bwa"), ("pya", "pya"), ("mwezi", "mwe-zi")],
)
def test_glide_joins_the_onset(word, gold):
    assert _split(word) == gold


# The Tusome Class 2 pupil's book parts a cluster a consonant at a time: daktari (p. 86), blanketi (p. 13), stima (p. 11).
@pytest.mark.parametrize(
    ("word", "gold"),
    [("daktari", "da-k-ta-ri"), ("mstari", "m-s-ta-ri"), ("skuli", "s-ku-li"), ("blanketi", "b-la-n-ke-ti"),
     ("stima", "s-ti-ma"), ("kiislamu", "ki-i-s-la-mu")],
)  # fmt: skip
def test_loanword_cluster_parts_a_consonant_at_a_time(word, gold):
    assert _split(word) == gold


@pytest.mark.parametrize("word", ["daktari", "mstari", "skuli"])
def test_loanword_clusters_are_flagged(word):
    assert has_consonant_cluster(word)


@pytest.mark.parametrize(
    "word",
    [
        "mbwa",
        "nyumba",
        "ng'ombe",
        "mwalimu",
        "mtoto",
        "kitabu",
        "nchi",
        "chakula",
        "shule",
        "dhahabu",
        "thelathini",
        "ghali",
    ],
)
def test_native_onsets_are_not_flagged(word):
    assert not has_consonant_cluster(word)


@pytest.mark.parametrize("word", ["", "123", "hello!", "brr"])
def test_rejects_non_words(word):
    with pytest.raises(ValueError):
        syllabify(word)


@pytest.mark.parametrize(("word", "gold"), [("rais", "ra-i-s"), ("kitab", "ki-ta-b")])
def test_a_final_consonant_stands_alone_as_the_books_print_rais(word, gold):
    # rais ra-i-s, Class 1 guide pp. 67-68; such a word is a loanword or a typo, so no syllable item uses it
    assert _split(word) == gold
    assert has_consonant_cluster(word)


def test_case_is_folded():
    assert _split("Mtoto") == "m-to-to"


# Whole-word splits printed under "Soma silabi na maneno." in the Tusome Kiswahili Class 1 teacher's guide (Ministry of
# Education, Kenya), cited by its printed page; eval_spec.yaml skills.sw_syllables.source names the book.
@pytest.mark.parametrize(
    ("word", "gold"),
    [
        ("mtoto", "m-to-to"),  # p. 37
        ("mtini", "m-ti-ni"),  # p. 35
        ("mbwa", "m-bwa"),  # p. 117
        ("mkubwa", "m-ku-bwa"),  # p. 117
        ("nchi", "n-chi"),  # p. 147
        ("mbuzi", "mbu-zi"),  # p. 137
        ("anaona", "a-na-o-na"),  # p. 35
        ("anakaa", "a-na-ka-a"),  # p. 35
        ("maua", "ma-u-a"),  # p. 11
        ("makaa", "ma-ka-a"),  # p. 27
        ("mkuu", "m-ku-u"),  # p. 27
        ("chui", "chu-i"),  # p. 92
        ("maendeleo", "ma-e-nde-le-o"),  # p. 147
        ("panzi", "pa-nzi"),  # p. 155
    ],
)
def test_matches_the_tusome_class_1_teachers_guide(word, gold):
    assert _split(word) == gold


# Each pattern the books print two ways passes in either form, alone or combined; nothing else is joined or parted.
@pytest.mark.parametrize(
    ("word", "forms"),
    [
        ("makaa", {"ma-ka-a", "ma-kaa"}),
        ("mguu", {"m-gu-u", "m-guu"}),
        ("panzi", {"pa-nzi"}),
        ("kusinzia", {"ku-si-nzi-a", "ku-si-n-zi-a"}),
        ("maandazi", {"ma-a-nda-zi", "maa-nda-zi"}),
        ("daktari", {"da-k-ta-ri"}),
        ("eropleni", {"e-ro-p-le-ni", "e-ro-ple-ni"}),
        ("kiislamu", {"ki-i-s-la-mu", "ki-i-sla-mu", "kii-s-la-mu"}),
        ("maua", {"ma-u-a"}),
        ("kiatu", {"ki-a-tu"}),
        ("mtoto", {"m-to-to"}),
        ("nchi", {"n-chi"}),
        ("mbuzi", {"mbu-zi"}),
        ("mbwa", {"m-bwa"}),
        ("kumtaka", {"ku-m-ta-ka"}),
        ("mwalimu", {"mwa-li-mu"}),
    ],
)
def test_accepted_splits_allow_only_the_tabled_patterns(word, forms):
    assert {"-".join(s) for s in accepted_splits(syllabify(word))} == forms


@pytest.mark.parametrize("word", ACCEPTED_WORD_SPLITS)
def test_a_listed_word_accepts_its_printed_split_and_no_other_word_borrows_it(word):
    printed = list(ACCEPTED_WORD_SPLITS[word][0])
    assert printed != syllabify(word) and printed in accepted_splits(syllabify(word))
    assert "".join(printed) == word


@pytest.mark.parametrize("pattern", ACCEPTED_SPLITS, ids=lambda pattern: pattern.name)
def test_each_tabled_pattern_writes_its_first_form_and_accepts_its_second(pattern):
    word = pattern.written.replace("-", "")
    assert "-".join(syllabify(word)) == pattern.written
    assert pattern.also_accepted.split("-") in accepted_splits(syllabify(word))
