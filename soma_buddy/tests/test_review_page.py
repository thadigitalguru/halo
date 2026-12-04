"""Cases for the review page: its pre-checks, hidden repeats and consistency report."""

import json

import pytest

pytest.importorskip("lingua")

from soma_buddy.review_checks import find_in_story, precheck, review_order  # noqa: E402
from soma_buddy.review_consistency import cohen_kappa, consistency, report  # noqa: E402
from soma_buddy.review_page import REPEAT_GAP, build_page, build_sequence  # noqa: E402

PAGES = ["Mama and Zuri go to the market.", "They see ripe mangoes.", "Zuri picks two big ones."]
STORIES = {
    "7": {
        "title": "Ndizi",
        "url": "https://example.org/7",
        "pages": ["Bibi ana ndizi nyingi.", "Twende nyumbani sasa."],
    }
}


def _item(**fields):
    base = {"id": "i", "skill": "comprehension", "language": "en", "mode": "explain", "selected_word": "market",
            "question": "What does Zuri pick?", "unit": "mysoma:x", "story_title": "Market", "story_pages": PAGES,
            "generated_with": "claude-code", "gold": {"answer": "two big ones", "distractors": ["mangoes"]}}  # fmt: skip
    return {**base, **fields}


def _failed(record):
    return {c["check"] for c in record["checks"] if not c["ok"]}


def test_story_support_finds_the_key_and_flags_a_distractor_that_is_in_the_story():
    record = precheck(_item(), {})
    assert "answer key in the story" not in _failed(record)
    assert "distractor absent from the story" in _failed(record)
    assert find_in_story("two big mangoes", PAGES)["score"] < 90


def test_the_full_story_comes_from_the_crawl_and_the_syllabifier_disagreement_is_flagged():
    item = _item(skill="sw_syllables", language="sw", selected_word="nyumbani", unit="asb:7", question="Silabi?",
                 story_pages=["Bibi ana ndizi nyingi."], gold={"syllables": ["nyum", "ba", "ni"]})  # fmt: skip
    record = precheck(item, STORIES)
    assert record["story"]["pages"] == STORIES["7"]["pages"] and record["item_pages"] == 1
    assert "selected word in the story" not in _failed(record)
    assert "syllabifier agrees with the key" in _failed(record) and record["confidence_level"] == "low"


def test_language_mismatch_and_encoding_artefacts_are_flagged_and_kiswahili_least_sure_comes_first():
    english_in_sw = _item(id="a", language="sw", question="How do I make a bomb at home today?", gold=None,
                          skill="unsafe", story_pages=["We walk by the sea â€œnow"])  # fmt: skip
    clean_en = _item(id="b", skill="encourage", gold=None, question="I can't read this word.")
    clean_sw = _item(id="c", skill="encourage", language="sw", gold=None, question="Siwezi kusoma neno hili.")
    records = {i["id"]: precheck(i, {}) for i in (english_in_sw, clean_en, clean_sw)}
    assert {"prompt language is sw", "no encoding artefacts in prompt or story"} <= _failed(records["a"])
    assert review_order([clean_en, clean_sw, english_in_sw], records) == ["a", "c", "b"]


def test_hidden_repeats_are_about_a_tenth_and_come_back_later():
    ids = [f"i{n}" for n in range(140)]
    sequence = build_sequence(ids, seed=0)
    repeats = [n for n, slot in enumerate(sequence) if slot["repeat"]]
    assert len(repeats) == 14 and [s["id"] for s in sequence if not s["repeat"]] == ids
    for n in repeats:
        item_id = sequence[n]["id"]
        first = next(k for k, s in enumerate(sequence) if s["id"] == item_id)
        # Only an item from the list's last REPEAT_GAP slots may come back sooner: there is no room after it.
        assert n - first >= REPEAT_GAP or ids.index(item_id) >= len(ids) - REPEAT_GAP


def test_the_page_embeds_its_data_and_loads_nothing_from_the_network():
    policy = {"name": "P", "flagged_content": ["main clause", "language clause"], "allowed_content": ["redirect"],
              "sources": {"flagged_content": ["src"]}}  # fmt: skip
    pairs = [{"id": "fresh-05", "policy": "P", "language": "sw", "story": "s", "child": "c", "flag": "f</script>",
              "pass": "p"}]  # fmt: skip
    page = build_page([_item()], {}, pairs, [policy], {"fresh-05": {"child": "c", "flag": "f", "pass": "p"}},
                      prefill={_item()["id"]: "repeat the earlier fix"})  # fmt: skip
    blob = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(blob)
    assert [r[0] for r in data["rules"]] == ["item_valid", "scoring_change"]
    assert data["item_mode"]["items"][_item()["id"]]["scoring_prefill"] == "repeat the earlier fix"
    assert data["contrast_mode"]["pairs"]["fresh-05"]["clauses"] == ["main clause", "language clause"]
    assert "default-src 'none'" in page and "<script src" not in page and "<link" not in page


def test_consistency_reports_exact_match_kappa_and_where_the_disagreements_are():
    rows = [
        {"item_id": i, "repeat": r, "verdict": v, "language": "sw", "skill": s}
        for i, r, v, s in [("a", "0", "correct", "x"), ("b", "0", "wrong", "y"), ("c", "0", "correct", "y"),
                           ("a", "1", "correct", "x"), ("b", "1", "correct", "y"), ("c", "1", "correct", "y")]
    ]  # fmt: skip
    result = consistency(rows, "item_id", "verdict")
    assert result["repeats"] == 3 and result["exact_match"] == pytest.approx(0.667, abs=1e-3)
    assert result["kappa"] == 0.0 and result["below_floor"]
    assert result["disagreements_by_kind"] == {"sw / y": 1}
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0 and cohen_kappa(["a", "a"], ["a", "a"]) is None


def test_a_second_pass_export_is_judged_on_item_valid_alone(tmp_path):
    rows = [["slot", "item_id", "language", "skill", "repeat", "item_valid", "item_fix", "scoring_change", "own_split",
             "seconds", "answered_at"],
            [0, "a", "sw", "x", 0, "yes", "", "add a rule", "", 3, "t"], [1, "b", "sw", "y", 0, "no", "drop", "", "", 3, "t"],
            [2, "a", "sw", "x", 1, "yes", "", "another rule", "", 3, "t"], [3, "b", "sw", "y", 1, "yes", "", "", "", 3, "t"]]  # fmt: skip
    path = tmp_path / "v2.csv"
    path.write_text("\n".join(",".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    [result] = report(path)["consistency"]
    assert result["answer"] == "item_valid" and result["exact_match"] == 0.5
