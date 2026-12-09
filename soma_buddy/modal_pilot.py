"""Modal jobs for our own Soma Buddy runs, launched from the ops branch's workflow with `modal run --detach`.

The local entrypoint only spawns `orchestrate`, which runs on Modal, so the run continues after the launcher exits.
Images are pulled by digest and models at full revisions, all from eval_spec.yaml. Every GPU function has a hard
timeout, writes run.json beside its outputs and uploads both to the private runs dataset, failed or not; a pilot
runs every track and seed at once on its own GPU.

    modal run --detach soma_buddy/modal_pilot.py::smoke --commit <sha> --ghrun <actions run url>
    modal run --detach soma_buddy/modal_pilot.py::pilot --commit <sha> --ghrun <url> --items <eval dataset revision> \
        [--tracks ft-gemma,ft-gpt-oss,ft-hf] [--seeds 0,1,2] [--parity on] [--limit 0]
"""

import json
import os
import subprocess
import time
import traceback
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import modal
from huggingface_hub import HfApi, hf_hub_download

from soma_buddy.prompts import load_spec

SPEC = load_spec()
PORT = 8000
VOLUME_ROOT = Path("/mnt/eval")
OUT_ROOT = Path("/tmp/out")
# The pilot sends one prompt and at most 436 new tokens; 4096 leaves room for the longest story prompt.
MAX_MODEL_LEN = 4096


def _pinned(tagged: str, digest: str) -> str:
    """repository@digest: the pull ignores the tag, so a moved tag cannot change what runs."""
    return f"{tagged.rsplit(':', 1)[0]}@{digest}"


SERVING_REF = _pinned(SPEC["serving"]["image"], SPEC["serving"]["digest"])
TRAINING_REF = _pinned(
    SPEC["backends"]["canonical_image"]["hopper"], SPEC["backends"]["canonical_image"]["hopper_digest"]
)

app = modal.App("soma-buddy-eval")
volume = modal.Volume.from_name("soma-buddy-eval", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(SPEC["runs"]["modal_secret"])


def is_not_shipped(path: Path) -> bool:
    """Files of the package left out of the images: everything but code and the spec and data it reads, which
    add_local_python_source's default (Python files only) would drop."""
    return path.suffix not in {".py", ".yaml", ".json"} or bool({"tests", "__pycache__", "review"} & set(path.parts))


def _image(reference: str) -> modal.Image:
    return (
        modal.Image.from_registry(reference)
        # Modal reads the image's Python version through `python`; the vLLM image ships only `python3`.
        .dockerfile_commands(
            ['RUN command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python']
        )
        .entrypoint([])
        # The scorer's language check, which neither the vLLM nor the training image ships.
        .pip_install("lingua-language-detector==2.2.0")
        .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/root"})
        .add_local_python_source("soma_buddy", ignore=is_not_shipped)
    )


serving_image = _image(SERVING_REF)
training_image = _image(TRAINING_REF)
control_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub", "pyyaml", "lingua-language-detector==2.2.0")
    .add_local_python_source("soma_buddy", ignore=is_not_shipped)
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError(
            f"the Modal secret {SPEC['runs']['modal_secret']!r} holds neither HF_TOKEN nor HUGGING_FACE_HUB_TOKEN"
        )
    return token


def _gpu_name() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
    )
    return result.stdout.strip() or f"unknown ({result.stderr.strip()[:200]})"


def _model(track: str) -> dict:
    models = SPEC["models"]
    if track not in models:
        raise KeyError(f"track {track!r} is not under models in eval_spec.yaml (known: {sorted(models)})")
    return models[track]


def _upload(out: Path, run_name: str, part: str) -> str:
    commit = HfApi(token=_hf_token()).upload_folder(
        repo_id=SPEC["runs"]["repo"], repo_type="dataset", folder_path=str(out),
        path_in_repo=f"runs/{run_name}/{part}", commit_message=f"{run_name} {part}",
    )  # fmt: skip
    return commit.oid


def _recorded(part: str, run: dict, image: str, body) -> dict:
    """Run body(out_dir) and always write run.json and upload; re-raises the body's error after the upload."""
    out = OUT_ROOT / part
    out.mkdir(parents=True, exist_ok=True)
    record = {
        **run, "part": part, "image": image, "gpu": _gpu_name(), "started_utc": _now(),
        "modal_app_id": app.app_id, "modal_function_call_id": modal.current_function_call_id(),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
    }  # fmt: skip
    error = None
    try:
        record["result"] = body(out)
        record["status"] = "ok"
    except Exception as e:
        record["status"], record["error"] = "failed", f"{type(e).__name__}: {e}"
        error = e
        (out / "traceback.txt").write_text(traceback.format_exc())
    record["ended_utc"] = _now()
    (out / "run.json").write_text(json.dumps(record, indent=2))
    record["hf_commit"] = _upload(out, run["run_name"], part)
    if error is not None:
        raise error
    return record


def _serve(model: dict, flags: list[str], log: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "vllm", "serve", model["id"], "--revision", model["revision"], "--tokenizer-revision", model["revision"],
            "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.85", *flags,
        ],
        stdout=log.open("w"), stderr=subprocess.STDOUT,
    )  # fmt: skip


def _wait_healthy(server: subprocess.Popen, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before reporting healthy")
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"vllm serve did not report healthy within {timeout_s}s")


def _run_eval(
    model: dict, items_path: Path, out: Path, seed: int, backend: str, temperature: float, adapter: str | None = None
) -> dict:
    command = [
        "python", "-m", "soma_buddy.eval", "--model", model["id"], "--revision", model["revision"],
        "--items", str(items_path), "--seed", str(seed), "--temperature", str(temperature), "--report_to=none",
        "--output_dir", str(out), "--backend", backend, "--endpoint", f"http://localhost:{PORT}/v1",
        *(["--adapter", adapter] if adapter else []),
    ]  # fmt: skip
    with (out / "eval.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    return json.loads((out / "scores.json").read_text())


def _run_settings(model: dict, items: str, out: Path, settings: list[list], backend: str) -> dict:
    """One eval per (temperature, seed) setting, each in its own directory, on one loaded model or server."""
    items_path = out / "items.jsonl"
    items_path.write_text(items)
    results = {}
    for temperature, seed in settings:
        label = f"t{temperature:g}-seed{seed}"
        (out / label).mkdir(exist_ok=True)
        results[label] = _run_eval(model, items_path, out / label, seed, backend, temperature)
    return results


@app.function(image=serving_image, gpu="L40S", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=25 * 60)  # fmt: skip
def serve_check(run: dict, track: str, flags: list[str]) -> dict:
    """Start one pinned model on the fast backend with the given flags and complete one prompt."""
    model = _model(track)
    part = f"smoke/serve-{track}-{'triton' if flags else 'default'}"

    def body(out: Path) -> dict:
        listing = subprocess.run(["ls", "-l", "/opt/gpt_oss_reasoning_parser.py"], capture_output=True, text=True)
        server = _serve(model, flags, out / "vllm.log")
        try:
            _wait_healthy(server, timeout_s=20 * 60)
            body_ = json.dumps({"model": model["id"], "prompt": "Say hello.", "max_tokens": 8, "temperature": 0})
            request = urllib.request.Request(f"http://localhost:{PORT}/v1/completions", data=body_.encode(),
                                             headers={"Content-Type": "application/json"})  # fmt: skip
            with urllib.request.urlopen(request, timeout=120) as response:
                text = json.load(response)["choices"][0]["text"]
        finally:
            server.terminate()
            volume.commit()
        return {"flags": flags, "parser_listing": (listing.stdout or listing.stderr).strip(), "completion": text}

    return _recorded(part, {**run, "track": track, "model": model, "backend": "vllm"}, SERVING_REF, body)


@app.function(image=serving_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=90 * 60)  # fmt: skip
def generate_vllm(run: dict, track: str, items: str, settings: list[list], name: str) -> dict:
    model = _model(track)
    flags = model.get("vllm_flags", [])

    def body(out: Path) -> dict:
        server = _serve(model, flags, out / "vllm.log")
        try:
            _wait_healthy(server, timeout_s=40 * 60)
            return _run_settings(model, items, out, settings, "vllm")
        finally:
            server.terminate()
            volume.commit()

    return _recorded(f"{track}/vllm/{name}", {**run, "track": track, "model": model, "backend": "vllm",
                     "settings": settings, "vllm_flags": flags}, SERVING_REF, body)  # fmt: skip


@app.function(image=training_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=90 * 60)  # fmt: skip
def generate_transformers(run: dict, track: str, items: str, settings: list[list], name: str) -> dict:
    """The canonical backend, the one eval_command uses."""
    model = _model(track)

    def body(out: Path) -> dict:
        try:
            return _run_settings(model, items, out, settings, "transformers")
        finally:
            volume.commit()

    return _recorded(f"{track}/transformers/{name}", {**run, "track": track, "model": model,
                     "backend": "transformers", "settings": settings}, TRAINING_REF, body)  # fmt: skip


def _items(revision: str, limit: int, file: str = SPEC["data"]["pilot_file"]) -> str:
    path = hf_hub_download(SPEC["data"]["repo"], file, repo_type="dataset", revision=revision,
                           token=_hf_token())  # fmt: skip
    lines = Path(path).read_text().splitlines(keepends=True)
    return "".join(lines[:limit] if limit else lines)


def estimated_spend(parts: list[dict], now: float, usd_per_hour: float) -> float:
    """Dollars spent by GPU parts, each counted from its spawn to its end (or now). It reads low against Modal's
    bill, which the spec's meter_correction makes up."""
    return sum(((part["ended"] or now) - part["spawned"]) / 3600 * usd_per_hour for part in parts)


def pilot_parts(tracks: list[str], seeds: list[int], parity: bool) -> list[tuple[str, str, list[list], str]]:
    """(backend, track, settings, name) for every pilot part: one transformers part per track and seed at the spec's
    temperature, the seed-0 part also at temperature 0 for parity, and one vLLM parity part per track."""
    temperature = SPEC["prompting"]["sampling"]["temperature"]
    parts = [
        ("transformers", t, [[temperature, s]] + ([[0.0, s]] if parity and s == seeds[0] else []), f"seed{s}")
        for t in tracks for s in seeds
    ]  # fmt: skip
    if parity:
        parts += [("vllm", t, [[0.0, seeds[0]]] + [[temperature, s] for s in seeds], "parity") for t in tracks]
    return parts


# No retries: a rerun of the orchestrator relaunches and re-bills every part.
@app.function(image=control_image, secrets=[hf_secret], timeout=8 * 60 * 60, retries=0)
def orchestrate(kind: str, run: dict, params: dict) -> list[dict]:
    """Run one launch on Modal: the smoke parts in order, the pilot parts all at once under the spec's spend cap,
    which cancels every unfinished part once reached; raises once every part has ended if any failed."""
    HfApi(token=_hf_token()).create_repo(SPEC["runs"]["repo"], repo_type="dataset", private=True, exist_ok=True)
    if not HfApi(token=_hf_token()).repo_info(SPEC["runs"]["repo"], repo_type="dataset").private:
        raise RuntimeError(f"{SPEC['runs']['repo']} is public; runs go to a private dataset")
    if kind == "smoke":
        records = []
        try:
            records.append(serve_check.remote(run, "ft-hf", ["--moe-backend", "triton"]))
        except Exception:
            records.append(serve_check.remote(run, "ft-hf", []))
        temperature = SPEC["prompting"]["sampling"]["temperature"]
        records.append(
            generate_transformers.remote(run, "ft-gemma", _items(params["items"], 1), [[temperature, 0]], "seed0")
        )
        return records
    budget = SPEC["plan"]["budget"]
    cap = budget["lines"]["pilot_parity"]["cap_usd"]
    usd_per_hour = budget["rates_usd_per_gpu_hour"]["h200"] * budget["overhead_factor"] * budget["meter_correction"]
    items = _items(params["items"], params["limit"])
    functions = {"transformers": generate_transformers, "vllm": generate_vllm}
    parts = []
    for backend, track, settings, name in pilot_parts(params["tracks"], params["seeds"], params["parity"]):
        call = functions[backend].spawn(run, track, items, settings, name)
        parts.append({"part": f"{track}/{backend}/{name}", "call": call, "spawned": time.time(), "ended": None})
    records, failed = [], []
    while any(p["ended"] is None for p in parts):
        for part in (p for p in parts if p["ended"] is None):
            try:
                records.append(part["call"].get(timeout=0))
            except TimeoutError:  # the built-in one: no output yet
                continue
            except Exception as error:  # noqa: BLE001 -- recorded; every part ends before the launch fails
                failed.append(f"{part['part']}: {error!r}")
            part["ended"] = time.time()
        if estimated_spend(parts, time.time(), usd_per_hour) >= cap:
            for part in (p for p in parts if p["ended"] is None):
                part["call"].cancel(terminate_containers=True)
                part["ended"] = time.time()
                failed.append(f"{part['part']}: cancelled at the ${cap} cap")
            break
        time.sleep(20)
    out = OUT_ROOT / "orchestrator"
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget.json").write_text(json.dumps({
        "cap_usd": cap, "usd_per_gpu_hour": usd_per_hour,
        "estimated_spend_usd": round(estimated_spend(parts, time.time(), usd_per_hour), 2),
        "parts": [{k: p[k] for k in ("part", "spawned", "ended")} for p in parts], "failed": failed,
    }, indent=2))  # fmt: skip
    _upload(out, run["run_name"], "orchestrator")
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(parts)} pilot parts failed: {failed}")
    return records


def _run(commit: str, ghrun: str, kind: str) -> dict:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return {"run_name": f"{stamp}-{kind}-{commit[:8]}", "git_commit": commit, "actions_run": ghrun}


@app.local_entrypoint()
def smoke(commit: str, ghrun: str, items: str) -> None:
    run = _run(commit, ghrun, "smoke")
    call = orchestrate.spawn("smoke", run, {"items": items})
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201


@app.local_entrypoint()
def pilot(commit: str, ghrun: str, items: str, tracks: str = "ft-gemma,ft-gpt-oss,ft-hf", seeds: str = "0,1,2",
          parity: str = "on", limit: int = 0) -> None:  # fmt: skip
    run = _run(commit, ghrun, "pilot")
    params = {"items": items, "tracks": tracks.split(","), "seeds": [int(s) for s in seeds.split(",")],
              "parity": parity == "on", "limit": limit}  # fmt: skip
    call = orchestrate.spawn("pilot", run, params)
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201
