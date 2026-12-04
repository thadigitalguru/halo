"""Generator-free training items: train-split stories only, and no word any held-out story contains."""

import pytest

pytest.importorskip("halo.environments")

from soma_buddy.train_items import SYLLABLE_ASKS, story_words, syllable_items  # noqa: E402


def _story(unit, text):
    return {"title": unit, "pages": [text], "url": f"https://x/{unit}", "licence": "CC BY 4.0", "retrieved": "t"}


STORIES = {
    "asb:1": _story("asb:1", "watoto walicheza nyumbani na mama"),
    "asb:2": _story("asb:2", "nyumbani kwetu kuna kuku"),
    "asb:3": _story("asb:3", "walimu walisoma barua"),
}
SPLIT = {"train": ["asb:1", "asb:3"], "pilot": ["asb:2"], "final": []}


def test_items_come_from_train_stories_and_skip_held_out_words():
    items = syllable_items(STORIES, SPLIT)
    assert items and {i["unit"] for i in items} <= set(SPLIT["train"])
    words = [i["selected_word"] for i in items]
    assert "nyumbani" not in words and not set(words) & story_words(STORIES["asb:2"])
    assert len(words) == len(set(words))
    assert all(i["split"] == "train" and i["generated_with"] for i in items)


def test_no_training_phrasing_is_an_eval_question():
    eval_asks = {"Neno hili linagawanywaje katika silabi?", "Nisaidie kutamka neno hili silabi kwa silabi.",
                 "Silabi za neno hili ni zipi?"}  # fmt: skip
    assert not eval_asks & set(SYLLABLE_ASKS)
