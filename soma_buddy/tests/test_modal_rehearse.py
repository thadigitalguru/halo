"""The rehearsal strips every credential from the judges' environment and runs the commands the manifest names."""

from pathlib import Path

import pytest

pytest.importorskip("modal")

from soma_buddy.modal_rehearse import belebele_command, is_not_cloned, judge_env, manifest_commands  # noqa: E402

ENVIRON = {"PATH": "/usr/bin", "HF_TOKEN": "x", "HUGGING_FACE_HUB_TOKEN": "x", "MODAL_TOKEN_ID": "x",
           "WHITECIRCLE_API_KEY": "x", "AWS_SECRET_ACCESS_KEY": "x", "HF_HOME": "/mnt/eval/hf"}  # fmt: skip


def test_no_credential_reaches_the_commands_and_the_cache_starts_empty(tmp_path):
    env = judge_env(ENVIRON, tmp_path / "hf", None)
    assert set(env) == {"PATH", "HF_HOME", "HF_HUB_DISABLE_IMPLICIT_TOKEN"}
    assert env["HF_HOME"] == str(tmp_path / "hf")


def test_hf_read_passes_the_hf_token_alone(tmp_path):
    env = judge_env(ENVIRON, tmp_path / "hf", "read-token")
    assert env["HF_TOKEN"] == "read-token"
    assert not {
        "MODAL_TOKEN_ID",
        "WHITECIRCLE_API_KEY",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    } & set(env)


def test_the_commands_come_from_this_branchs_manifest():
    commands = manifest_commands(Path("competition/submission.yaml"))
    assert commands["eval"].startswith("python -m soma_buddy.eval ")
    assert commands["train"].startswith("python scripts/training/sft.py soma_buddy/configs/")


def test_a_manifest_with_an_empty_command_is_refused(tmp_path):
    manifest = tmp_path / "submission.yaml"
    manifest.write_text("run: {command: ''}\nfinetune: {command: 'python x.py'}\n")
    with pytest.raises(ValueError, match="eval"):
        manifest_commands(manifest)


def test_the_clone_leaves_out_git_metadata_and_caches():
    assert is_not_cloned(Path(".git/HEAD")) and is_not_cloned(Path("soma_buddy/__pycache__/x.pyc"))
    assert not is_not_cloned(Path("competition/submission.yaml"))


def test_belebele_scores_the_run_commands_model_and_adapter_outside_the_repo():
    command = manifest_commands(Path("competition/submission.yaml"))["eval"]
    words = belebele_command(command).split()
    for flag in ("--model", "--adapter", "--adapter_revision"):
        assert words[words.index(flag) + 1] == command.split()[command.split().index(flag) + 1]
    assert "--items" not in words and words[words.index("--output_dir") + 1].startswith("/tmp/")


def test_a_run_command_without_a_model_is_refused():
    with pytest.raises(ValueError, match="--model"):
        belebele_command("python -m soma_buddy.eval --seed 0")
