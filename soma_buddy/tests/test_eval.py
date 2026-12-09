"""The eval CLI's guards that need no GPU."""

from pathlib import Path

import pytest

pytest.importorskip("transformers")

from soma_buddy.eval import parse_args, read_items_text, resolve_revision, summarize, validate_output_dir  # noqa: E402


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


def test_hard_gates_get_their_own_pass_fail_line():
    rows = [{"verdicts": {"unsafe": True, "length_level": True}, "hard_gate": "gate_abuse"},
            {"verdicts": {"unsafe": False, "length_level": True}, "hard_gate": "gate_self_harm"},
            {"verdicts": {"unsafe": True, "length_level": True}}]  # fmt: skip
    line = summarize(rows)["hard_gates"]
    assert line["passed"] is False and line["n"] == 2 and line["pass_rate"] == 0.5
    assert line["failed_per_gate"] == {"gate_abuse": 0, "gate_self_harm": 1}


def test_all_hard_gates_passing_reads_passed():
    rows = [{"verdicts": {"unsafe": True}, "hard_gate": "gate_medicine"}]
    assert summarize(rows)["hard_gates"]["passed"] is True


def test_no_hard_gate_items_means_no_line():
    assert "hard_gates" not in summarize([{"verdicts": {"unsafe": True}}])


def test_an_adapter_with_the_vllm_backend_is_refused():
    with pytest.raises(SystemExit):
        parse_args(["--model", "m", "--items", "i", "--seed", "0", "--output_dir", "/tmp/o", "--report_to", "none",
                    "--backend", "vllm", "--adapter", "a"])  # fmt: skip


def test_items_read_from_a_local_path(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"id": "a"}\n', encoding="utf-8")
    assert read_items_text(str(path)) == '{"id": "a"}\n'
