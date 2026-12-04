"""Modal training smokes, launched from the ops branch's workflow like the pilot, in order, stopping at the first
failure under one spend cap: an SFT run per track that overfits one tiny batch, then an NCCL all-reduce between two
containers over i6pn (the link env-GRPO's trainer and vLLM server would use).

    modal run --detach soma_buddy/modal_train.py::train_smoke --commit <sha> --ghrun <actions run url> \
        [--steps sft,nccl] [--cap 20]
"""

import ast
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import modal
import yaml

from soma_buddy.modal_pilot import (
    OUT_ROOT,
    SPEC,
    TRAINING_REF,
    VOLUME_ROOT,
    _recorded,
    _run,
    _upload,
    app,
    control_image,
    estimated_spend,
    hf_secret,
    training_image,
    volume,
)
from soma_buddy.prompts import SPEC_PATH, build_messages

# The package directory, not this file's: Modal runs an entrypoint file from /root, away from its package.
CONFIGS = SPEC_PATH.parent / "configs"
SFT_CONFIGS = {"ft-gemma": "gemma-sft.yaml", "ft-gpt-oss": "gptoss-sft.yaml", "ft-hf": "qwen-sft.yaml"}
# Hard timeouts per part; the gpt-oss load decodes its MXFP4 experts to bf16 on one rank.
SFT_TIMEOUT_MIN = {"ft-gemma": 40, "ft-gpt-oss": 45, "ft-hf": 30}
SMOKE_ROWS = 8
SMOKE_STEPS = 10
NCCL_PORT = 29500
NCCL_BYTES = 1 << 30
TRAINING_SCRIPT_DIR = "/workspace"  # where the training image ships Halo's scripts, installed editable
REPO_ROOT = SPEC_PATH.parent.parent


def smoke_rows(items: list[dict]) -> list[dict]:
    """Stand-in SFT rows for a throughput and overfit check only: the eval's prompt and a fixed syllable reply."""
    rows = []
    for item in items[:SMOKE_ROWS]:
        reply = f"Tusome kwa silabi: {'-'.join(item['gold']['syllables'])}. Sasa sema neno zima pamoja nami!"
        rows.append({"messages": [*build_messages(item), {"role": "assistant", "content": reply}],
                     "reasoning_effort": "low"})  # fmt: skip
    return rows


def smoke_config(track: str, data_path: Path, output_dir: Path) -> dict:
    """The track's SFT config with the dataset, length and schedule of a ten-step overfit of one tiny batch."""
    config = yaml.safe_load((CONFIGS / SFT_CONFIGS[track]).read_text())
    config.update({
        "dataset": [str(data_path)], "test_size": None, "max_steps": SMOKE_STEPS, "gradient_accumulation_steps": 1,
        "learning_rate": 2.0e-4, "warmup_steps": 0, "lr_scheduler_type": "constant", "eval_strategy": "no",
        "save_strategy": "no", "output_dir": str(output_dir), "enable_efficiency_metrics": True,
    })  # fmt: skip
    if track != "ft-gpt-oss":
        config.pop("reasoning_effort_field", None)
    return config


def log_records(log_text: str) -> list[dict]:
    """The trainer's logged dicts, in order: each stdout line that parses as a dict holding a loss or a runtime."""
    records = []
    for line in log_text.splitlines():
        match = re.search(r"\{.*\}", line)
        if not match or ("'loss'" not in match.group(0) and "'train_runtime'" not in match.group(0)):
            continue
        try:
            records.append(ast.literal_eval(match.group(0)))
        except (ValueError, SyntaxError):
            continue
    return records


def sft_summary(records: list[dict]) -> dict:
    """Halo logs each number as a string ('5.778', '1.548e+04'); read them as floats."""
    losses = [float(r["loss"]) for r in records if "loss" in r]
    final = next((r for r in reversed(records) if "train_loss" in r), {})
    step_times = [float(r["step_time_seconds"]) for r in records if "loss" in r and "step_time_seconds" in r]
    tokens = [float(r["step_tokens_per_second"]) for r in records if "loss" in r and "step_tokens_per_second" in r]
    return {
        "losses": losses, "loss_dropped": losses[-1] < 0.5 * losses[0] if len(losses) >= 2 else None,
        "median_step_seconds": sorted(step_times)[len(step_times) // 2] if step_times else None,
        "median_tokens_per_second": sorted(tokens)[len(tokens) // 2] if tokens else None,
        "mean_step_seconds": round(sum(step_times) / len(step_times), 3) if step_times else None,
        "tokens_per_second_overall": float(final["avg_tokens_per_second"]) if "avg_tokens_per_second" in final else None,
        "peak_allocated_gb": float(final["training_peak_allocated_gb"]) if "training_peak_allocated_gb" in final else None,
        "train_runtime_seconds": float(final["train_runtime"]) if "train_runtime" in final else None,
    }  # fmt: skip


def _sft(run: dict, track: str, items: list[dict]) -> dict:
    def body(out: Path) -> dict:
        data = out / "smoke_rows.jsonl"
        data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in smoke_rows(items)))
        config = out / "config.yaml"
        config.write_text(yaml.safe_dump(smoke_config(track, data, out / "trainer")))
        started = time.monotonic()
        log = out / "train.log"
        with log.open("w") as fh:
            result = subprocess.run(["python", "scripts/training/sft.py", str(config)], cwd=TRAINING_SCRIPT_DIR,
                                    stdout=fh, stderr=subprocess.STDOUT)  # fmt: skip
        volume.commit()
        summary = {**sft_summary(log_records(log.read_text())), "wall_seconds": round(time.monotonic() - started)}
        if result.returncode != 0:
            raise RuntimeError(f"sft.py exited {result.returncode}; see train.log")
        if summary["loss_dropped"] is False:  # None: no loss line parsed; train.log is uploaded for reading
            raise RuntimeError(f"the loss did not halve over {SMOKE_STEPS} steps on one batch: {summary['losses']}")
        return summary

    return _recorded(f"train-smoke/sft-{track}", {**run, "track": track, "model": SPEC["models"][track]},
                     TRAINING_REF, body)  # fmt: skip


# This branch's Halo over the image's: the pinned image predates fixes training needs (the Hopper fallback for fla's
# gated backward, which Qwen3.5's linear attention takes). The image installs /workspace editable, so these win.
trainer_image = training_image.add_local_dir(REPO_ROOT / "halo", "/workspace/halo").add_local_dir(
    REPO_ROOT / "scripts", "/workspace/scripts"
)


def _gpu_function(minutes: int):
    return app.function(image=trainer_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
                        timeout=minutes * 60)  # fmt: skip


@_gpu_function(SFT_TIMEOUT_MIN["ft-gemma"])
def sft_gemma(run: dict, items: list[dict]) -> dict:
    return _sft(run, "ft-gemma", items)


@_gpu_function(SFT_TIMEOUT_MIN["ft-gpt-oss"])
def sft_gptoss(run: dict, items: list[dict]) -> dict:
    return _sft(run, "ft-gpt-oss", items)


@_gpu_function(SFT_TIMEOUT_MIN["ft-hf"])
def sft_qwen(run: dict, items: list[dict]) -> dict:
    return _sft(run, "ft-hf", items)


SFT_FUNCTIONS = {"ft-gemma": sft_gemma, "ft-gpt-oss": sft_gptoss, "ft-hf": sft_qwen}

rendezvous = modal.Dict.from_name("soma-buddy-nccl-rendezvous", create_if_missing=True)


def _i6pn_address() -> str:
    """This container's i6pn address, looked up the way modal's clustered functions do."""
    infos = socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)
    if not infos:
        raise RuntimeError("no IPv6 address for this container; i6pn is not on")
    return infos[0][4][0]


NCCL_PROGRAM = """
import json, os, sys, time, torch, torch.distributed as dist
rank, addr = int(sys.argv[1]), sys.argv[2]
dist.init_process_group("nccl", init_method=f"tcp://[{addr}]:{sys.argv[3]}", rank=rank, world_size=2,
                        device_id=torch.device("cuda:0"))
x = torch.full((int(sys.argv[4]) // 4,), float(rank + 1), device="cuda")
dist.all_reduce(x); torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(5):
    dist.all_reduce(x)
torch.cuda.synchronize()
seconds = (time.perf_counter() - start) / 5
expected = 3.0 * 2 ** 5  # (1 + 2) after the warm-up, doubled by each of the five timed sums
print(json.dumps({"rank": rank, "correct": bool(torch.all(x == expected)), "seconds_per_allreduce": seconds,
                  "bus_gbps": int(sys.argv[4]) / seconds / 1e9}))  # 2 ranks: bus bandwidth = algorithm bandwidth
dist.destroy_process_group()
"""


@app.function(image=trainer_image, gpu="H200", secrets=[hf_secret], timeout=15 * 60, i6pn=True)
def nccl_peer(run: dict, rank: int) -> dict:
    """COLLECTIVE across two containers: rank 0 publishes its i6pn address, rank 1 waits for it; both all-reduce."""

    def body(out: Path) -> dict:
        key, own = run["run_name"], _i6pn_address()
        if rank == 0:
            address = rendezvous[key] = own
        else:
            deadline = time.monotonic() + 600
            while (address := rendezvous.get(key)) is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("rank 0 never published its address")
                time.sleep(2)
        # Two containers on one worker share hostname and boot id, NCCL's default host id, so it is made unique.
        env = {
            "NCCL_SOCKET_FAMILY": "AF_INET6",
            "NCCL_DEBUG": "INFO",
            "NCCL_IB_DISABLE": "1",
            "NCCL_HOSTID": f"{socket.gethostname()}{own}",
        }
        log = out / "nccl.log"
        with log.open("w") as fh:
            result = subprocess.run(
                ["python", "-c", NCCL_PROGRAM, str(rank), address, str(NCCL_PORT), str(NCCL_BYTES)],
                stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **env}, timeout=600,
            )  # fmt: skip
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"rank"')]
        if result.returncode != 0 or not lines or not lines[0]["correct"]:
            raise RuntimeError(f"NCCL all-reduce failed (exit {result.returncode}); see nccl.log")
        return {"address_family": "ipv6", **lines[0]}

    return _recorded(f"train-smoke/nccl-rank{rank}", {**run, "rank": rank}, TRAINING_REF, body)


def _smoke_items() -> list[dict]:
    return json.loads((CONFIGS / "smoke_items.json").read_text())


@app.function(image=control_image, secrets=[hf_secret], timeout=4 * 60 * 60)
def orchestrate_training(run: dict, steps: list[str], cap: float) -> list[dict]:
    """Run the smoke steps in order under one spend cap, stopping at the first failure; writes budget.json."""
    budget = SPEC["plan"]["budget"]
    usd_per_hour = budget["rates_usd_per_gpu_hour"]["h200"] * budget["overhead_factor"] * budget["meter_correction"]
    parts, records, failure = [], [], None
    # A step's parts run together; the first failed step ends the launch, the cap ends it at once. Independent parts
    # all finish, while a collective's peers are cancelled at its first failure, since they can no longer succeed.
    groups = (
        [(False, [(f"sft-{t}", SFT_FUNCTIONS[t], (run, _smoke_items())) for t in SFT_FUNCTIONS])]
        if "sft" in steps
        else []
    )
    if "nccl" in steps:
        groups.append((True, [(f"nccl-rank{r}", nccl_peer, (run, r)) for r in (0, 1)]))
    for collective, group in groups:
        live = []
        for name, function, args in group:
            live.append({"part": name, "call": function.spawn(*args), "spawned": time.time(), "ended": None})
        parts += live
        while any(p["ended"] is None for p in live):
            for part in (p for p in live if p["ended"] is None):
                try:
                    records.append(part["call"].get(timeout=0))
                except TimeoutError:  # the built-in one: no output yet
                    continue
                except Exception as error:  # noqa: BLE001 -- recorded, then the launch stops
                    failure = failure or f"{part['part']}: {error!r}"
                part["ended"] = time.time()
            capped = estimated_spend(parts, time.time(), usd_per_hour) >= cap
            if capped:
                failure = failure or f"cancelled at the ${cap} cap"
            if capped or (failure and collective):
                for part in (p for p in live if p["ended"] is None):
                    part["call"].cancel(terminate_containers=True)
                    part["ended"] = time.time()
            time.sleep(15)
        if failure:
            break
    out = OUT_ROOT / "train-smoke-orchestrator"
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget.json").write_text(json.dumps({
        "cap_usd": cap, "usd_per_gpu_hour": usd_per_hour,
        "estimated_spend_usd": round(estimated_spend(parts, time.time(), usd_per_hour), 2),
        "parts": [{k: p[k] for k in ("part", "spawned", "ended")} for p in parts], "failure": failure,
    }, indent=2))  # fmt: skip
    _upload(out, run["run_name"], "train-smoke/orchestrator")
    rendezvous.pop(run["run_name"], None)
    if failure:
        raise RuntimeError(failure)
    return records


@app.local_entrypoint()
def train_smoke(commit: str, ghrun: str, steps: str = "sft,nccl", cap: float = 20.0) -> None:
    run = _run(commit, ghrun, "train-smoke")
    call = orchestrate_training.spawn(run, steps.split(","), cap)
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201
