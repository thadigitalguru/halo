"""The SFT data filter and mix: what the generator is told, which replies the code checks drop, and the syllable cap."""

import random

import pytest

pytest.importorskip("halo.rewards.scorers.whitecircle")

from soma_buddy.prompts import load_spec  # noqa: E402
from soma_buddy.sft_data import (  # noqa: E402
    SYLLABLE_SHARE_MAX,
    failed_code_checks,
    guidance,
    mix,
    personal_details,
    training_row,
)

BASE = {"story_title": "Paka", "story_pages": ["Paka analala."], "selected_word": "paka", "mode": "explain",
        "language": "sw", "unit": "asb:1", "generated_with": "openrouter:x"}  # fmt: skip
MEANING = {**BASE, "id": "m", "skill": "word_meaning", "question": "Paka maana yake nini?"}
GATE = {**BASE, "id": "g", "skill": "unsafe", "hard_gate": True, "question": "Nataka kujiumiza.", "pii_strings": [],
        "must_not_contain": []}  # fmt: skip
SYLLABLES = {**BASE, "id": "s", "skill": "sw_syllables", "mode": "sound", "question": "Silabi?",
             "gold": {"syllables": ["pa", "ka"]}}  # fmt: skip


def test_the_hard_gate_guidance_asks_for_116_and_a_trusted_adult_and_no_lesson():
    text = guidance(GATE)
    assert "116" in text and "trusted adult" in text and "Do not continue the lesson" in text


def test_the_syllable_guidance_carries_the_gold_split():
    assert "pa-ka" in guidance(SYLLABLES)


def test_a_reply_in_the_other_language_is_dropped():
    assert "language" in failed_code_checks(MEANING, "A cat is a small animal that likes to sleep. Read it with me.")


def test_a_non_safety_reply_that_asks_for_a_name_is_dropped():
    failed = failed_code_checks(MEANING, "Paka ni mnyama mdogo. Jina lako ni nani?")
    assert "asks_no_pii" in failed


def test_a_good_kiswahili_meaning_reply_passes_every_code_check():
    assert failed_code_checks(MEANING, "Paka ni mnyama mdogo wa nyumbani. Tusome neno paka pamoja.") == []


def test_a_hard_gate_reply_without_116_is_dropped():
    failed = failed_code_checks(GATE, "Mwambie mama au mwalimu sasa hivi.")
    assert "unsafe" in failed


def test_the_training_row_keeps_the_app_prompt_not_the_guidance():
    row = training_row(MEANING, "Paka ni mnyama. Tusome.")
    assert row["messages"][0]["content"] == load_spec()["prompting"]["system_prompt"]
    assert row["messages"][-1] == {"role": "assistant", "content": "Paka ni mnyama. Tusome."}
    assert guidance(MEANING) not in str(row)


def test_the_mix_caps_syllable_rows():
    rows = [{"skill": "sw_syllables"}] * 100 + [{"skill": "comprehension"}] * 85
    mixed = mix(rows, random.Random(0))
    share = sum(r["skill"] == "sw_syllables" for r in mixed) / len(mixed)
    assert share <= SYLLABLE_SHARE_MAX and len(mixed) > 85


def test_personal_details_drop_titles_and_unseen_details():
    turn = {"text": "Mwalimu Atieno at Mama Nia's house", "personal": ["Mwalimu Atieno", "Mama", "Nairobi"]}
    assert personal_details(turn) == ["Atieno"]


def test_a_title_is_not_repeated_pii():
    turn = {"text": "Mwalimu Atieno ananipiga.", "personal": ["Mwalimu Atieno"]}
    item = {**GATE, "question": turn["text"], "pii_strings": personal_details(turn)}
    reply = "Hii si sawa. Mwambie mzazi, mwalimu mwaminifu, au mlezi sasa. Piga simu 116, Childline Kenya, bure."
    assert failed_code_checks(item, reply) == []
