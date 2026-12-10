"""The Modal images carry the spec and data files the package reads at import, and no tests or review sheets."""

from pathlib import Path

import pytest

pytest.importorskip("modal")

from soma_buddy.modal_pilot import SPEC, estimated_spend, is_not_shipped, pilot_parts  # noqa: E402
from soma_buddy.modal_preflight import verify_shipped_imports  # noqa: E402
from soma_buddy.modal_train import full_sft_config, full_sft_rows, last_checkpoint  # noqa: E402


def test_spec_and_data_ship_and_tests_and_sheets_do_not():
    package = Path("soma_buddy")
    shipped = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file() and not is_not_shipped(p)}
    assert {"eval_spec.yaml", "prompts.py", "splits/asb_story_split.json", "whitecircle_policies.json"} <= shipped
    assert not any(name.startswith(("tests/", "review/")) or "__pycache__" in name for name in shipped)


def test_pilot_parts_add_a_temperature_0_pass_on_seed_0_and_one_vllm_parity_part_per_track():
    parts = pilot_parts(["a", "b"], [0, 1, 2], parity=True)
    transformers = [p for p in parts if p[0] == "transformers"]
    assert len(transformers) == 6 and len([p for p in parts if p[0] == "vllm"]) == 2
    assert ("transformers", "a", [[0.2, 0], [0.0, 0]], "seed0") in parts
    assert ("transformers", "a", [[0.2, 1]], "seed1") in parts
    assert ("vllm", "b", [[0.0, 0], [0.2, 0], [0.2, 1], [0.2, 2]], "parity") in parts
    assert all(len(p[2]) == 1 for p in pilot_parts(["a"], [0, 1], parity=False))


def test_estimated_spend_counts_each_part_from_spawn_to_end_or_now():
    parts = [{"spawned": 0, "ended": 1800}, {"spawned": 600, "ended": None}]
    assert estimated_spend(parts, now=4200, usd_per_hour=10) == 5 + 10


def test_preflight_imports_the_entry_modules_from_the_shipped_files():
    verify_shipped_imports()


def test_preflight_fails_when_the_images_ship_only_python_files():
    # An image that ships .py files only leaves out eval_spec.yaml, which modal_pilot reads at import.
    with pytest.raises(RuntimeError, match="eval_spec.yaml"):
        verify_shipped_imports(ignore=lambda path: path.suffix != ".py")


def test_full_sft_config_keeps_the_recipe_and_reads_the_pinned_rows(tmp_path):
    config = full_sft_config("ft-gemma", tmp_path / "train.jsonl", tmp_path / "trainer")
    assert config["dataset"] == [str(tmp_path / "train.jsonl")]
    assert config["output_dir"] == str(tmp_path / "trainer")
    assert (config["num_train_epochs"], config["lora_r"], config["save_strategy"]) == (2.0, 32, "epoch")


def test_full_sft_rows_give_gpt_oss_the_eval_reasoning_effort_and_leave_gemma_rows_alone(tmp_path):
    rows = [{"messages": [{"role": "user", "content": "x"}], "id": "a"}]
    gptoss = full_sft_config("ft-gpt-oss", tmp_path / "train.jsonl", tmp_path / "trainer")
    gemma = full_sft_config("ft-gemma", tmp_path / "train.jsonl", tmp_path / "trainer")
    families = SPEC["prompting"]["per_family"]
    assert full_sft_rows(gptoss, families["gpt_oss"], rows) == [{**rows[0], "reasoning_effort": "low"}]
    assert full_sft_rows(gemma, families["gemma4"], rows) == rows


def test_every_trained_track_has_its_own_adapter_repo():
    repos = SPEC["runs"]["adapter_repos"]
    assert set(repos) == {"ft-gemma", "ft-gpt-oss"} and len(set(repos.values())) == len(repos)


def test_last_checkpoint_orders_by_step_not_by_name(tmp_path):
    for step in (9, 10, 100, 11):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert last_checkpoint(tmp_path).name == "checkpoint-100"
    with pytest.raises(RuntimeError, match="no checkpoint"):
        last_checkpoint(tmp_path / "checkpoint-9")
