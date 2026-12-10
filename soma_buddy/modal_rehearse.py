"""Rehearsal of the judges' rerun on Modal: this branch's tree replaces the public Halo image's /workspace, as the
judges' `-v $(pwd):/workspace` does, and the manifest's run command and training command run as written, with no
token in their environment and an empty Hugging Face cache. Training stops once it has logged its first steps.

    modal run --detach soma_buddy/modal_rehearse.py::rehearse --commit <sha> --ghrun <url> --track ft-gemma \
        [--hf_read on]

--hf_read on passes the HF read token to both commands, for the time the model and dataset repos are still private.
"""

import json
import os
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
EVAL_TIMEOUT_MIN = 60
TRAIN_TIMEOUT_MIN = 40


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


def _replace_workspace() -> None:
    for child in WORKSPACE.iterdir():
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    shutil.copytree(CLONE, WORKSPACE, dirs_exist_ok=True)


def _run_eval(command: str, env: dict, out: Path) -> dict:
    log = out / "eval.log"
    with log.open("w") as handle:
        result = subprocess.run(["bash", "-lc", command], cwd=WORKSPACE, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, timeout=EVAL_TIMEOUT_MIN * 60)  # fmt: skip
    if result.returncode != 0:
        raise RuntimeError(f"the run command exited {result.returncode}; see eval.log")
    output_dir = Path(command.split("--output_dir", 1)[1].split()[0].lstrip("="))
    scores = json.loads((output_dir / "scores.json").read_text())
    shutil.copy(output_dir / "scores.json", out / "scores.json")
    return {"headline_deterministic": scores.get("headline_deterministic"), "hard_gates": scores.get("hard_gates")}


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


@app.function(image=rehearsal_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=(EVAL_TIMEOUT_MIN + TRAIN_TIMEOUT_MIN + 10) * 60)  # fmt: skip
def rehearse_part(run: dict, track: str, hf_read: bool) -> dict:
    def body(out: Path) -> dict:
        _replace_workspace()
        commands = manifest_commands(WORKSPACE / "competition" / "submission.yaml")
        hf_home = VOLUME_ROOT / "rehearsal" / run["run_name"] / "hf"
        env = judge_env(dict(os.environ), hf_home, _hf_token() if hf_read else None)
        result = {"commands": commands, "hf_read": hf_read}
        try:
            result["eval"] = _run_eval(commands["eval"], env, out)
            result["train"] = _run_train(commands["train"], env, out)
        finally:
            shutil.rmtree(hf_home.parent, ignore_errors=True)
        return result

    return _recorded(f"rehearsal/{track}", {**run, "track": track}, TRAINING_REF, body)


@app.local_entrypoint()
def rehearse(commit: str, ghrun: str, track: str, hf_read: str = "on") -> None:
    run = _run(commit, ghrun, "rehearsal")
    call = rehearse_part.spawn(run, track, hf_read == "on")
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201
