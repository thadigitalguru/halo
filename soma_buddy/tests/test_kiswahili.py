"""Hand-written cases for soma_buddy.kiswahili, grouped by the rule each one exercises."""

import pytest

from soma_buddy.kiswahili import accepted_splits, has_consonant_cluster, syllabify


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


@pytest.mark.parametrize(("word", "gold"), [("daktari", "da-kta-ri"), ("mstari", "m-sta-ri"), ("skuli", "sku-li")])
def test_loanword_cluster_is_one_onset(word, gold):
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


@pytest.mark.parametrize("word", ["", "123", "kitab", "hello!", "brr"])
def test_rejects_non_words(word):
    with pytest.raises(ValueError):
        syllabify(word)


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
    ],
)
def test_matches_the_tusome_class_1_teachers_guide(word, gold):
    assert _split(word) == gold


# The guide joins a doubled vowel in some words and splits it in others: kadhaa ka-dhaa (p. 157), mguu m-guu (p. 115),
# makaa ma-ka-a and mkuu m-ku-u (p. 27). Two different vowels are always split (maua ma-u-a, p. 11).
@pytest.mark.parametrize(
    ("word", "forms"),
    [
        ("makaa", {"ma-ka-a", "ma-kaa"}),
        ("mguu", {"m-gu-u", "m-guu"}),
        ("maandazi", {"ma-a-nda-zi", "maa-nda-zi"}),
        ("maua", {"ma-u-a"}),
        ("kiatu", {"ki-a-tu"}),
        ("mtoto", {"m-to-to"}),
    ],
)
def test_accepted_splits_join_only_a_doubled_vowel(word, forms):
    assert {"-".join(s) for s in accepted_splits(syllabify(word))} == forms
