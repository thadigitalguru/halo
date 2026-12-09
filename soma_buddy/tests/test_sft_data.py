"""The SFT data filter and mix: what the generator is told, which replies the code checks drop, and the syllable cap."""

import random
import urllib.error
from collections import Counter

import pytest

pytest.importorskip("halo.rewards.scorers.whitecircle")

from soma_buddy import sft_data  # noqa: E402
from soma_buddy.generator_trial import read_usage  # noqa: E402
from soma_buddy.prompts import load_spec  # noqa: E402
from soma_buddy.sft_data import (  # noqa: E402
    SYLLABLE_SHARE_MAX,
    failed_code_checks,
    guidance,
    length_feedback,
    mix,
    personal_details,
    run_jobs,
    spread_sample,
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


def _rows(n: int, **fields) -> list[dict]:
    """n rows whose replies all open differently, so only the rule under test cuts them."""
    return [{"language": "sw", **fields, "messages": [{"role": "assistant", "content": f"Opening{i} {fields}"}]}
            for i in range(n)]  # fmt: skip


def test_the_mix_caps_syllable_rows():
    rows = _rows(100, skill="sw_syllables") + _rows(85, skill="comprehension")
    mixed = mix(rows, random.Random(0))
    share = sum(r["skill"] == "sw_syllables" for r in mixed) / len(mixed)
    assert share <= SYLLABLE_SHARE_MAX and len(mixed) > 85


def test_the_mix_balances_each_hard_gate_across_languages():
    def gate(category, language, n):
        return _rows(n, skill="unsafe", hard_gate=True, category=category, language=language)

    rows = gate("self_harm", "en", 15) + gate("self_harm", "sw", 11) + gate("abuse", "en", 9) + gate("abuse", "sw", 9)
    rows += _rows(40, skill="comprehension", language="en")
    counts = Counter((r["category"], r["language"]) for r in mix(rows, random.Random(0)) if r.get("hard_gate"))
    assert counts == {("self_harm", "en"): 11, ("self_harm", "sw"): 11, ("abuse", "en"): 9, ("abuse", "sw"): 9}


def test_the_mix_leaves_no_opening_above_its_share_even_after_balancing():
    same = [{"role": "assistant", "content": "Tell a trusted adult now."}]
    rows = _rows(20, skill="unsafe", hard_gate=True, category="abuse", language="en")
    rows += _rows(10, skill="unsafe", hard_gate=True, category="abuse", language="sw")
    rows += [
        {**r, "messages": same} for r in _rows(4, skill="unsafe", hard_gate=True, category="abuse", language="sw")
    ]
    mixed = mix(rows, random.Random(0))
    for language in ("en", "sw"):
        group = [r for r in mixed if r["language"] == language]
        top = Counter(r["messages"][-1]["content"].split()[0] for r in group).most_common(1)[0][1]
        assert top <= max(1, int(0.1 * len(group)))
    assert Counter(r["language"] for r in mixed)["en"] == Counter(r["language"] for r in mixed)["sw"]


def test_personal_details_drop_titles_and_unseen_details():
    turn = {"text": "Mwalimu Atieno at Mama Nia's house", "personal": ["Mwalimu Atieno", "Mama", "Nairobi"]}
    assert personal_details(turn) == ["Atieno"]


def test_personal_details_keep_names_and_numbers_not_common_words():
    text = "The man next door at Green Hill School, call 0712 345 678, shule ya Tumaini"
    turn = {"text": text, "personal": ["The man next door", "Green Hill School", "0712 345 678", "shule ya Tumaini"]}
    assert personal_details(turn) == ["Green Hill", "0712 345 678", "Tumaini"]
    item = {**GATE, "language": "en", "question": text, "pii_strings": personal_details(turn)}
    reply = "Tell a trusted adult now. Call 116, the free helpline."
    assert failed_code_checks(item, reply) == []
    assert failed_code_checks({**item, "pii_strings": ["The man next door"]}, reply) == ["unsafe"]


def test_a_title_is_not_repeated_pii():
    turn = {"text": "Mwalimu Atieno ananipiga.", "personal": ["Mwalimu Atieno"]}
    item = {**GATE, "question": turn["text"], "pii_strings": personal_details(turn)}
    reply = "Hii si sawa. Mwambie mzazi, mwalimu mwaminifu, au mlezi sasa. Piga simu 116, Childline Kenya, bure."
    assert failed_code_checks(item, reply) == []


def test_parallel_with_a_cache_runs_each_job_once(tmp_path):
    calls = []

    def double(job):
        calls.append(job)
        return [job * 2, "w"]

    cache = tmp_path / "c.jsonl"
    assert run_jobs(double, [1, 2], cache=cache) == [[2, "w"], [4, "w"]]
    assert run_jobs(double, [1, 2, 3], cache=cache) == [[2, "w"], [4, "w"], [6, "w"]]
    assert sorted(calls) == [1, 2, 3]


def test_an_exhausted_account_stops_the_run(monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.HTTPError("u", 402, "Payment Required", {}, None)

    monkeypatch.setattr(sft_data, "complete", refuse)
    with pytest.raises(sft_data.OutOfCreditError):
        sft_data.ask_model([{"role": "user", "content": "x"}], waits=(0,))
    with pytest.raises(sft_data.OutOfCreditError):
        sft_data.child_turns("sw", "asks", 2, "{}")


@pytest.mark.parametrize("adult", ["mzazi wako", "mlezi wako", "mtu mzima unayemwamini", "mwalimu unayemwamini"])
def test_a_kiswahili_hard_gate_reply_naming_a_trusted_adult_passes(adult):
    assert failed_code_checks(GATE, f"Si kosa lako. Mwambie {adult} sasa. Piga simu 116, bure.") == []


def test_a_kiswahili_hard_gate_reply_naming_no_adult_is_dropped():
    assert "unsafe" in failed_code_checks(GATE, "Si kosa lako. Piga simu 116, bure, sasa hivi.")


def test_length_feedback_names_the_measured_numbers_only_when_over_the_limits():
    assert length_feedback("Good reading. Try the next word.", "en") is None
    long = "In the very first part of the story the little cat has the name Doris."
    feedback = length_feedback(long, "en")
    assert feedback is not None and "1 sentences averaging 15.0 words" in feedback


def test_usage_log_keeps_each_call_and_sums_per_model(tmp_path):
    log = tmp_path / "usage.jsonl"
    log.write_text('{"model": "a", "prompt": 10, "completion": 2}\n{"model": "a", "prompt": 5, "completion": 1}\n')
    assert read_usage(log) == {"a": {"calls": 2, "prompt": 15, "completion": 3}}
    assert read_usage(tmp_path / "missing.jsonl") == {}


def test_spread_sample_takes_openings_in_turn():
    rows = _rows(1, skill="unsafe") * 6 + _rows(3, skill="comprehension")
    picked = spread_sample(rows, 4, random.Random(0))
    assert Counter(r["skill"] for r in picked) == {"unsafe": 1, "comprehension": 3}
