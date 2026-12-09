"""No dataset file carries double-encoded text (eval_spec.yaml data rules). Scans every JSON and JSONL file in the
package, and every one under SOMA_DATA_DIR when it is set (the local copies of the datasets)."""

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("ftfy")

from soma_buddy.storybook import MOJIBAKE, repair_row, repair_text  # noqa: E402

PACKAGE = Path(__file__).parent.parent


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)


def _dataset_files() -> list[Path]:
    roots = [PACKAGE] + ([Path(os.environ["SOMA_DATA_DIR"])] if os.environ.get("SOMA_DATA_DIR") else [])
    return sorted(p for root in roots for pattern in ("*.json", "*.jsonl") for p in root.rglob(pattern))


def _broken(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    rows = (
        [json.loads(line) for line in text.splitlines() if line.strip()]
        if path.suffix == ".jsonl"
        else [json.loads(text)]
    )
    return [s[:80] for row in rows for s in _strings(row) if MOJIBAKE.search(s)]


@pytest.mark.parametrize("path", _dataset_files(), ids=lambda p: p.name)
def test_no_dataset_file_carries_double_encoded_text(path):
    assert _broken(path) == []


def test_repair_undoes_double_encoding_and_keeps_genuine_text():
    assert repair_text("Walisema, â€œHatutatambaa tena.â€\x9d") == "Walisema, “Hatutatambaa tena.”"
    assert repair_text("NdabÃ¨ asked") == "Ndabè asked"
    assert repair_text("wajinga.Â\nWatoto") == "wajinga.\nWatoto"
    for genuine in ("!Âu is a name", "“curly” quotes stay", "Hapo zamani za kale"):
        assert repair_text(genuine) == genuine
    row = {"pages": ["The brideâ€™s family"], "n": 3}
    assert repair_row(row) == {"pages": ["The bride’s family"], "n": 3}
