"""The Modal images carry the spec and data files the package reads at import, and no tests or review sheets."""

from pathlib import Path

import pytest

pytest.importorskip("modal")

from soma_buddy.modal_pilot import is_not_shipped  # noqa: E402


def test_spec_and_data_ship_and_tests_and_sheets_do_not():
    package = Path("soma_buddy")
    shipped = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file() and not is_not_shipped(p)}
    assert {"eval_spec.yaml", "prompts.py", "splits/asb_story_split.json", "whitecircle_policies.json"} <= shipped
    assert not any(name.startswith(("tests/", "review/")) or "__pycache__" in name for name in shipped)
