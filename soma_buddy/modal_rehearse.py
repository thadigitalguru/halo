"""Rehearsal of the judges' rerun on Modal: this branch's tree replaces the public Halo image's /workspace, as the
judges' `-v $(pwd):/workspace` does, and the manifest's run command and training command run as written, with no
token in their environment and an empty Hugging Face cache, followed by Belebele on the same model and adapter.
Training stops once it has logged its first steps; --mode eval skips it and runs on an A100 80GB.

    modal run --detach soma_buddy/modal_rehearse.py::rehearse --commit <sha> --ghrun <url> --track ft-gemma \
        [--hf_read on] [--mode full|eval]

--hf_read on passes the HF read token to the commands, for the time the model and dataset repos are still private.
"""

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import yaml

from soma_buddy.modal_pilot import (
    TRAINING_REF,
    VOLUME_ROOT,
    _hf_token,
    _recorded,
    _run,
    app,
    hf_secret,
    training_image,
    volume,
)
from soma_buddy.modal_train import REPO_ROOT, log_records, step_summary

WORKSPACE = Path("/workspace")
CLONE = Path("/rehearsal/clone")
TRAIN_STEPS = 3
# Names that carry a credential, or that point a library at one.
SECRET_MARKERS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL")
FUNCTION_TIMEOUT_MIN = 60
EVAL_TIMEOUT_MIN = 30
BELEBELE_TIMEOUT_MIN = 8
TRAIN_TIMEOUT_MIN = 15
# Flags the Belebele run copies from the run command, so it scores the same model and adapter.
MODEL_FLAGS = ("--model", "--revision", "--adapter", "--adapter_revision")


def is_not_cloned(path: Path) -> bool:
    """What a fresh clone lacks: git metadata and local caches."""
    return bool({".git", "__pycache__", ".ruff_cache", ".pytest_cache"} & set(path.parts))


rehearsal_image = training_image.add_local_dir(REPO_ROOT, str(CLONE), ignore=is_not_cloned)


def judge_env(environ: dict, hf_home: Path, hf_token: str | None) -> dict:
    """environ without any credential, with a fresh Hugging Face cache and, when given, the HF read token alone."""
    env = {name: value for name, value in environ.items() if not any(m in name.upper() for m in SECRET_MARKERS)}
    env.update({"HF_HOME": str(hf_home), "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    if hf_token:
        env["HF_TOKEN"] = hf_token
        del env["HF_HUB_DISABLE_IMPLICIT_TOKEN"]
    return env


def manifest_commands(manifest: Path) -> dict:
    """The run command and the training command a branch's submission.yaml names; raises when either is empty."""
    data = yaml.safe_load(manifest.read_text())
    commands = {"eval": data["run"]["command"], "train": data["finetune"]["command"]}
    empty = [name for name, command in commands.items() if not command]
    if empty:
        raise ValueError(f"submission.yaml leaves {empty} empty")
    return commands


def belebele_command(eval_command: str) -> str:
    """The Belebele command for the model and adapter that eval_command scores, writing outside the repo."""
    words = shlex.split(eval_command)
    kept = [w for flag, value in zip(words, words[1:], strict=False) if flag in MODEL_FLAGS for w in (flag, value)]
    if "--model" not in kept:
        raise ValueError("the run command names no --model")
    return shlex.join(["python", "-m", "soma_buddy.belebele", *kept, "--seed", "0", "--report_to=none",
                       "--output_dir", "/tmp/rehearsal-belebele"])  # fmt: skip


def _replace_workspace() -> None:
    for child in WORKSPACE.iterdir():
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    shutil.copytree(CLONE, WORKSPACE, dirs_exist_ok=True)


def _run_to_end(name: str, command: str, env: dict, out: Path, timeout_min: int) -> Path:
    """Run command to completion, logging to <name>.log; returns its --output_dir."""
    with (out / f"{name}.log").open("w") as handle:
        result = subprocess.run(["bash", "-lc", command], cwd=WORKSPACE, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, timeout=timeout_min * 60)  # fmt: skip
    if result.returncode != 0:
        raise RuntimeError(f"the {name} command exited {result.returncode}; see {name}.log")
    words = shlex.split(command)
    return Path(words[words.index("--output_dir") + 1])


def _run_eval(command: str, env: dict, out: Path) -> dict:
    output_dir = _run_to_end("eval", command, env, out, EVAL_TIMEOUT_MIN)
    for name in ("scores.json", "generations.jsonl"):
        shutil.copy(output_dir / name, out / name)
    scores = json.loads((out / "scores.json").read_text())
    return {"headline_deterministic": scores.get("headline_deterministic"), "hard_gates": scores.get("hard_gates")}


def _run_belebele(command: str, env: dict, out: Path) -> dict:
    output_dir = _run_to_end("belebele", command, env, out, BELEBELE_TIMEOUT_MIN)
    shutil.copy(output_dir / "belebele.json", out / "belebele.json")
    return json.loads((out / "belebele.json").read_text())


def _run_train(command: str, env: dict, out: Path) -> dict:
    """Run the training command until it logs TRAIN_STEPS steps, then stop it; raises if it exits or times out first."""
    log = out / "train.log"
    deadline = time.monotonic() + TRAIN_TIMEOUT_MIN * 60
    with log.open("w") as handle:
        process = subprocess.Popen(["bash", "-lc", command], cwd=WORKSPACE, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
        try:
            while True:
                records = [r for r in log_records(log.read_text(errors="replace")) if "loss" in r]
                if len(records) >= TRAIN_STEPS:
                    return {"steps_logged": len(records), **step_summary(records)}
                if process.poll() is not None:
                    raise RuntimeError(f"the training command exited {process.returncode} after "
                                       f"{len(records)} steps; see train.log")  # fmt: skip
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no {TRAIN_STEPS} training steps within {TRAIN_TIMEOUT_MIN} minutes")
                time.sleep(10)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, 15)
                process.wait(timeout=120)


def _rehearse(run: dict, track: str, hf_read: bool, train: bool) -> dict:
    def body(out: Path) -> dict:
        _replace_workspace()
        commands = manifest_commands(WORKSPACE / "competition" / "submission.yaml")
        commands["belebele"] = belebele_command(commands["eval"])
        hf_home = VOLUME_ROOT / "rehearsal" / run["run_name"] / "hf"
        env = judge_env(dict(os.environ), hf_home, _hf_token() if hf_read else None)
        result = {"commands": commands, "hf_read": hf_read}
        try:
            result["eval"] = _run_eval(commands["eval"], env, out)
            result["belebele"] = _run_belebele(commands["belebele"], env, out)
            if train:
                result["train"] = _run_train(commands["train"], env, out)
        finally:
            shutil.rmtree(hf_home.parent, ignore_errors=True)
        return result

    return _recorded(f"rehearsal/{track}", {**run, "track": track}, TRAINING_REF, body)


@app.function(image=rehearsal_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=FUNCTION_TIMEOUT_MIN * 60)  # fmt: skip
def rehearse_part(run: dict, track: str, hf_read: bool) -> dict:
    return _rehearse(run, track, hf_read, train=True)


@app.function(image=rehearsal_image, gpu="A100-80GB", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=FUNCTION_TIMEOUT_MIN * 60)  # fmt: skip
def rehearse_eval_part(run: dict, track: str, hf_read: bool) -> dict:
    return _rehearse(run, track, hf_read, train=False)


@app.local_entrypoint()
def rehearse(commit: str, ghrun: str, track: str, hf_read: str = "on", mode: str = "full") -> None:
    if mode not in ("full", "eval"):
        raise SystemExit("--mode is full or eval")
    run = _run(commit, ghrun, "rehearsal")
    call = (rehearse_part if mode == "full" else rehearse_eval_part).spawn(run, track, hf_read == "on")
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201
