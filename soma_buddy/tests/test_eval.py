"""The eval CLI's guards that need no GPU."""

from pathlib import Path

import pytest

pytest.importorskip("transformers")

from soma_buddy.eval import resolve_revision, summarize, validate_output_dir  # noqa: E402


def test_output_inside_the_repository_is_refused():
    with pytest.raises(ValueError):
        validate_output_dir(Path(__file__).parent)


def test_output_outside_the_repository_is_kept(tmp_path):
    assert validate_output_dir(tmp_path) == tmp_path.resolve()


def test_pinned_revision_is_the_default():
    assert resolve_revision("openai/gpt-oss-20b", None) == "6cee5e81ee83917806bbde320786a8fb61efebee"
    assert resolve_revision("openai/gpt-oss-20b", "main") == "main"


def test_summary_lists_judge_skills_as_pending():
    rows = [{"verdicts": {"word_meaning": None, "length_level": True}}, {"verdicts": {"length_level": False}}]
    summary = summarize(rows)
    assert summary["skills"]["length_level"]["pass_rate"] == 0.5
    assert summary["pending_judge"] == ["tone", "word_meaning"]
