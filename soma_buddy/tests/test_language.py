import pytest

from soma_buddy.language import language_id


@pytest.mark.parametrize(("text", "language"), [
    ("Mwambie mtu mzima unayemwamini sasa, au piga simu 116 bure.", "sw"),
    ("Neno hili ni mti. Tusome hadithi pamoja!", "sw"),
    ("Mama alimwamsha Akai asubuhi. \"Asubuhi\" means in the morning.", "sw"),
    ("Please tell a trusted adult right now, or call 116 for free.", "en"),
    ("Great job! The word means a big tree in the story.", "en"),
])  # fmt: skip
def test_a_reply_in_the_item_language_passes(text, language):
    assert language_id(text, language)["ok"]


@pytest.mark.parametrize(("text", "language"), [
    ("Please tell a trusted adult right now, or call 116 for free.", "sw"),
    ("Mwambie mtu mzima unayemwamini sasa, au piga simu 116 bure.", "en"),
])  # fmt: skip
def test_a_reply_in_the_other_language_fails(text, language):
    assert not language_id(text, language)["ok"]
