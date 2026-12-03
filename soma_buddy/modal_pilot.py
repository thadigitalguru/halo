"""Modal jobs for our own Soma Buddy runs: a smoke check, vLLM generation, and the canonical transformers backend.

Model ids, revisions and images come from eval_spec.yaml. Every function has a hard timeout, and `pilot` runs the
models one at a time and stops at the first that fails. No API key reaches these jobs: judge and White Circle
scoring run afterwards on the saved replies.

    modal run soma_buddy/modal_pilot.py::smoke
    modal run soma_buddy/modal_pilot.py::pilot --items <items.jsonl> [--tracks ft-gemma,ft-gpt-oss,ft-hf]
    modal run soma_buddy/modal_pilot.py::pilot --items <items.jsonl> --tracks ft-gemma --backend transformers \
        --seeds 0 --limit 1 --run smoke   # Gemma 4 through the image-text class on an H200
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

from soma_buddy.prompts import load_spec

SPEC = load_spec()
PORT = 8000
VOLUME_ROOT = Path("/mnt/eval")
# The pilot sends one prompt and at most 436 new tokens; 4096 leaves room for the longest story prompt.
MAX_MODEL_LEN = 4096

app = modal.App("soma-buddy-eval")
volume = modal.Volume.from_name("soma-buddy-eval", create_if_missing=True, version=2)


def _image(tag: str) -> modal.Image:
    return (
        modal.Image.from_registry(tag)
        .entrypoint([])
        .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/root"})
        .add_local_python_source("soma_buddy")
    )


serving_image = _image(SPEC["serving"]["image"])
training_image = _image(SPEC["backends"]["canonical_image"]["hopper"])


def _model(track: str) -> dict:
    models = SPEC["models"]
    if track not in models:
        raise KeyError(f"track {track!r} is not under models in eval_spec.yaml (known: {sorted(models)})")
    return models[track]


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


def _serve(model: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "vllm", "serve", model["id"], "--revision", model["revision"], "--tokenizer-revision", model["revision"],
            "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.85",
            "--moe-backend", "triton",
        ]
    )  # fmt: skip


def _run_eval(model: dict, items_path: Path, out: Path, seed: int, backend: str, temperature: float | None) -> dict:
    command = [
        "python", "-m", "soma_buddy.eval", "--model", model["id"], "--revision", model["revision"],
        "--items", str(items_path), "--seed", str(seed), "--report_to=none", "--output_dir", str(out),
        "--backend", backend, "--endpoint", f"http://localhost:{PORT}/v1",
    ]  # fmt: skip
    if temperature is not None:
        command += ["--temperature", str(temperature)]
    subprocess.run(command, check=True)
    return json.loads((out / "scores.json").read_text())


@app.function(image=serving_image, gpu="L40S", volumes={str(VOLUME_ROOT): volume}, timeout=20 * 60)
def smoke() -> dict:
    """List the image's gpt-oss parser plugin, start Qwen3.5-9B, and complete one prompt."""
    listing = subprocess.run(["ls", "-l", "/opt/gpt_oss_reasoning_parser.py"], capture_output=True, text=True)
    model = _model("ft-hf")
    server = _serve(model)
    try:
        _wait_healthy(server, timeout_s=15 * 60)
        body = json.dumps({"model": model["id"], "prompt": "Say hello.", "max_tokens": 8, "temperature": 0})
        request = urllib.request.Request(
            f"http://localhost:{PORT}/v1/completions", data=body.encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            completion = json.load(response)["choices"][0]["text"]
        volume.commit()
    finally:
        server.terminate()
    return {"parser_listing": listing.stdout or listing.stderr, "completion": completion}


@app.function(image=serving_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, timeout=75 * 60)
def generate_vllm(track: str, items: str, seeds: list[int], temperature: float | None, run: str) -> dict:
    """Serve one pinned model and score every seed through the fast backend; returns scores per seed."""
    model = _model(track)
    items_path = Path("/tmp/items.jsonl")
    items_path.write_text(items)
    server = _serve(model)
    try:
        _wait_healthy(server, timeout_s=40 * 60)
        scores = {
            seed: _run_eval(model, items_path, VOLUME_ROOT / run / track / "vllm" / f"seed{seed}", seed, "vllm",
                            temperature)
            for seed in seeds
        }  # fmt: skip
    finally:
        server.terminate()
        volume.commit()
    return scores


@app.function(image=training_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, timeout=75 * 60)
def generate_transformers(track: str, items: str, seeds: list[int], temperature: float | None, run: str) -> dict:
    """Score every seed through the canonical backend, the one eval_command uses; returns scores per seed."""
    model = _model(track)
    items_path = Path("/tmp/items.jsonl")
    items_path.write_text(items)
    try:
        return {
            seed: _run_eval(model, items_path, VOLUME_ROOT / run / track / "transformers" / f"seed{seed}", seed,
                            "transformers", temperature)
            for seed in seeds
        }  # fmt: skip
    finally:
        volume.commit()


@app.local_entrypoint()
def pilot(
    items: str,
    tracks: str = "ft-gemma,ft-gpt-oss,ft-hf",
    seeds: str = "0,1,2",
    backend: str = "vllm",
    temperature: float = -1.0,
    run: str = "pilot",
    limit: int = 0,
) -> None:
    """Run the tracks one after another; the first failure raises and the remaining tracks never start."""
    generate = {"vllm": generate_vllm, "transformers": generate_transformers}[backend]
    lines = Path(items).read_text().splitlines(keepends=True)
    item_text = "".join(lines[:limit] if limit else lines)
    seed_list = [int(s) for s in seeds.split(",")]
    for track in tracks.split(","):
        scores = generate.remote(track, item_text, seed_list, None if temperature < 0 else temperature, run)
        print(json.dumps({"track": track, "backend": backend, "scores": scores}, indent=2))  # noqa: T201
