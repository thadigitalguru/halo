"""Modal job: generate Soma Buddy pilot replies from each base model, served by Halo's vLLM image.

Generation only. Scoring runs afterwards on CPU from the saved replies (soma_buddy/eval.py --score_only), so no
API key ever reaches the GPU job. Run: modal run soma_buddy/modal_pilot.py --model <track>
"""

import subprocess
import time
import urllib.request
from pathlib import Path

import modal

SERVING_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000

# Hub id, pinned revision, extra `vllm serve` flags. Mirrors soma_buddy/eval_spec.yaml `models` and `per_family`.
MODELS = {
    "ft-gemma": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7d", []),
    "ft-gpt-oss": (
        "openai/gpt-oss-20b",
        "6cee5e81ee83",
        ["--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss"],
    ),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c20223623576", []),
    "qwen3.6-35b-a3b": ("Qwen/Qwen3.6-35B-A3B", "345d467b117d", []),
}

app = modal.App("soma-buddy-pilot")
image = (
    modal.Image.from_registry(SERVING_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/mnt/eval/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_dir(Path(__file__).parent, "/soma_buddy")
)
volume = modal.Volume.from_name("soma-buddy-eval", create_if_missing=True, version=2)


def _wait_healthy(timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"vllm serve did not report healthy within {timeout_s}s")


@app.function(image=image, gpu="H200", volumes={"/mnt/eval": volume}, timeout=90 * 60)
def generate(track: str, items: str, seeds: list[int]) -> None:
    model_id, revision, extra = MODELS[track]
    server = subprocess.Popen(
        ["vllm", "serve", model_id, "--revision", revision, "--tokenizer-revision", revision,
         "--port", str(PORT), "--dtype", "auto", "--max-model-len", "4096",
         "--gpu-memory-utilization", "0.85", "--moe-backend", "triton", *extra]
    )
    try:
        _wait_healthy(timeout_s=40 * 60)
        for seed in seeds:
            out = Path(f"/mnt/eval/pilot/{track}/seed{seed}")
            subprocess.run(
                ["python", "/soma_buddy/eval.py", "--generate_only", "--endpoint", f"http://localhost:{PORT}/v1",
                 "--model", model_id, "--family_of", track, "--items", items, "--seed", str(seed),
                 "--report_to=none", "--output_dir", str(out)],
                check=True,
            )
        volume.commit()
    finally:
        server.terminate()


@app.local_entrypoint()
def main(model: str, items: str = "/soma_buddy/items/pilot.jsonl", seeds: str = "0,1,2") -> None:
    generate.remote(model, items, [int(s) for s in seeds.split(",")])
