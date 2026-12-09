"""Cases for applying the participant's item review."""

import pytest

from soma_buddy.item_review import apply_review, read_verdicts

ITEMS = [{"id": i, "gold": "a"} for i in ("ok", "amb", "wrong", "fixed", "dropfix")]
VERDICTS = {
    "ok": {"verdict": "correct", "fix": ""},
    "amb": {"verdict": "ambiguous", "fix": ""},
    "wrong": {"verdict": "wrong", "fix": ""},
    "fixed": {"verdict": "wrong", "fix": "answer is b"},
    "dropfix": {"verdict": "ambiguous", "fix": "just drop it"},
}
FIXES = {"fixed": {"gold": "b"}, "dropfix": "drop"}


def test_unfixed_ambiguous_and_wrong_items_are_dropped_and_fixes_wait():
    kept, dropped, waiting = apply_review(ITEMS, VERDICTS, FIXES)
    assert [k["id"] for k in kept] == ["ok"]
    assert dropped == ["amb", "wrong", "dropfix"] and waiting == ["fixed"]


def test_a_fix_is_kept_only_after_re_review_marks_it_correct():
    kept, _, waiting = apply_review(ITEMS, VERDICTS, FIXES, {"fixed": {"verdict": "correct", "fix": ""}})
    assert waiting == [] and kept[-1] == {"id": "fixed", "gold": "b", "review": "fixed and re-reviewed"}
    kept, dropped, _ = apply_review(ITEMS, VERDICTS, FIXES, {"fixed": {"verdict": "ambiguous", "fix": ""}})
    assert "fixed" in dropped and [k["id"] for k in kept] == ["ok"]


def test_a_fix_without_an_entry_or_a_sheet_that_misses_items_fails():
    with pytest.raises(ValueError, match="fixes have no entry"):
        apply_review(ITEMS, VERDICTS, {"dropfix": "drop"})
    with pytest.raises(ValueError, match="sheet and items differ"):
        apply_review(ITEMS[:4], VERDICTS, FIXES)
    with pytest.raises(ValueError, match="lacks"):
        apply_review(
            ITEMS, VERDICTS, {**FIXES, "fixed": {"answer": "b"}}, {"fixed": {"verdict": "correct", "fix": ""}}
        )


def test_a_blank_verdict_fails(tmp_path):
    sheet = tmp_path / "s.csv"
    sheet.write_text("item_id,verdict,fix\nx,Correct,\ny,,\n")
    with pytest.raises(ValueError, match="no verdict"):
        read_verdicts(sheet)
    sheet.write_text("item_id,verdict,fix\nx,Correct ,\n")
    assert read_verdicts(sheet) == {"x": {"verdict": "correct", "fix": ""}}


def test_the_review_page_export_counts_the_first_showing_not_the_repeat(tmp_path):
    sheet = tmp_path / "s.csv"
    sheet.write_text(
        "﻿slot,item_id,language,skill,repeat,verdict,fix,own_split,seconds,answered_at\n"
        "0,x,sw,encourage,0,wrong,drop,,3.1,t\n1,y,sw,encourage,0,correct,,,2.0,t\n2,x,sw,encourage,1,correct,,,1.5,t\n",
        encoding="utf-8",
    )
    assert read_verdicts(sheet) == {"x": {"verdict": "wrong", "fix": "drop"}, "y": {"verdict": "correct", "fix": ""}}
