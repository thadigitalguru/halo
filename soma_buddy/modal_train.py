"""Modal training smokes, launched from the ops branch's workflow like the pilot, in order, stopping at the first
failure under one spend cap: an SFT run per track that overfits one tiny batch, an NCCL all-reduce between two
containers over i6pn, and an offline GRPO run of a few steps on base-Gemma rollouts of train syllable prompts.
Beside them, the full Gemma SFT and the final eval of base and SFT, under one cap.

    modal run --detach soma_buddy/modal_train.py::train_smoke --commit <sha> --ghrun <actions run url> \
        [--steps sft,nccl,offline-grpo] [--cap 20]
    modal run --detach soma_buddy/modal_train.py::sft_eval --commit <sha> --ghrun <url> --data <train dataset sha> \
        --items <eval dataset sha> [--seeds 0,1,2] [--cap 15]
"""

import ast
import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import modal
import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from soma_buddy.modal_pilot import (
    OUT_ROOT,
    SERVING_REF,
    SPEC,
    TRAINING_REF,
    VOLUME_ROOT,
    _hf_token,
    _items,
    _model,
    _recorded,
    _run,
    _run_eval,
    _run_settings,
    _serve,
    _upload,
    _wait_healthy,
    app,
    control_image,
    estimated_spend,
    hf_secret,
    serving_image,
    training_image,
    volume,
)
from soma_buddy.prompts import SPEC_PATH, build_messages, require_family

# The package directory, not this file's: Modal runs an entrypoint file from /root, away from its package.
CONFIGS = SPEC_PATH.parent / "configs"
SFT_CONFIGS = {"ft-gemma": "gemma-sft.yaml", "ft-gpt-oss": "gptoss-sft.yaml", "ft-hf": "qwen-sft.yaml"}
# Hard timeouts per part; the gpt-oss load decodes its MXFP4 experts to bf16 on one rank.
FULL_SFT_TIMEOUT_MIN = 150
FINAL_EVAL_TIMEOUT_MIN = 150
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
    if not config.get("packing"):  # every step sees the whole tiny batch, as one packed row does
        config["per_device_train_batch_size"] = SMOKE_ROWS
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


def step_summary(records: list[dict]) -> dict:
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
        summary = {**step_summary(log_records(log.read_text())), "wall_seconds": round(time.monotonic() - started)}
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

GPTOSS_DIAG_PROGRAM = """
import json, sys, torch
from openai_harmony import (Conversation, DeveloperContent, HarmonyEncodingName, Message, ReasoningEffort, Role,
                            SystemContent, load_harmony_encoding)
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Mxfp4Config
from halo.data.collators.factory import select_data_collator

model_id, revision, marker, rows_path = sys.argv[1:5]
row = json.loads(open(rows_path).readline())
tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
config = AutoConfig.from_pretrained(model_id, revision=revision)
config._attn_implementation = "flash_attention_3"  # what the smoke trained with on H200, so the same collator runs
generation = GenerationConfig.from_pretrained(model_id, revision=revision)
effort = row["reasoning_effort"]
text = tok.apply_chat_template(row["messages"], tokenize=False, reasoning_effort=effort)
ids = tok(text, add_special_tokens=False)["input_ids"]
collator = select_data_collator(tok, train_on_completions_only=True, packing=True, assistant_message_template=marker,
                                model_config=config, generation_config=generation)
batch = collator([{"input_ids": ids}])
labels = batch["labels"][0].tolist()
trained = [t for t, label in zip(batch["input_ids"][0].tolist(), labels) if label != -100]
encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
messages = [Message.from_role_and_content(Role.SYSTEM, SystemContent.new().with_reasoning_effort(ReasoningEffort.LOW))]
for m in row["messages"]:
    if m["role"] == "system":
        messages.append(Message.from_role_and_content(Role.DEVELOPER, DeveloperContent.new().with_instructions(m["content"])))
    elif m["role"] == "user":
        messages.append(Message.from_role_and_content(Role.USER, m["content"]))
    else:
        messages.append(Message.from_role_and_content(Role.ASSISTANT, m["content"]).with_channel("final"))
reference = tok.decode(encoding.render_conversation_for_training(Conversation.from_messages(messages)))
report = {"rendered": text, "harmony_reference": reference, "render_equals_reference": text == reference,
          "tokens": len(ids), "trained_tokens": len(trained), "trained_text": tok.decode(trained),
          "collator": type(collator).__name__}

model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="eager", quantization_config=Mxfp4Config(dequantize=True))
model.eval()
prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
prompt_ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
with torch.no_grad():
    out = model.generate(prompt_ids, max_new_tokens=256, do_sample=False)
own = out[0, prompt_ids.shape[1]:]
report["own_reply"] = tok.decode(own)

def mean_loss(full_ids, start):
    with torch.no_grad():
        logits = model(full_ids).logits[0, start - 1:-1].float()
    return torch.nn.functional.cross_entropy(logits, full_ids[0, start:]).item()

smoke = torch.tensor([ids], device="cuda")
first = next(i for i, label in enumerate(labels) if label != -100)
smoke_trained = torch.tensor([labels], device="cuda") != -100
def smoke_loss():
    with torch.no_grad():
        logits = model(smoke).logits[0, :-1].float()
    target, keep = smoke[0, 1:], smoke_trained[0, 1:]
    return torch.nn.functional.cross_entropy(logits[keep], target[keep]).item()

losses = {"live_sinks": {"own_reply": mean_loss(out, prompt_ids.shape[1]), "smoke_reply": smoke_loss()}}
for layer in model.model.layers:
    layer.self_attn.sinks.data.fill_(torch.finfo(layer.self_attn.sinks.dtype).min)
losses["reset_sinks"] = {"own_reply": mean_loss(out, prompt_ids.shape[1]), "smoke_reply": smoke_loss()}
report["mean_loss_per_trained_token"] = losses
print("DIAG " + json.dumps(report, ensure_ascii=False))
"""


@_gpu_function(30)
def gptoss_diag(run: dict, items: list[dict]) -> dict:
    """The gpt-oss smoke row's render and loss mask against the openai-harmony reference, and the base model's loss on
    its own greedy reply and on the smoke reply, with its attention sinks live and reset."""

    def body(out: Path) -> dict:
        rows = out / "smoke_rows.jsonl"
        rows.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in smoke_rows(items)))
        model = SPEC["models"]["ft-gpt-oss"]
        marker = yaml.safe_load((CONFIGS / SFT_CONFIGS["ft-gpt-oss"]).read_text())["assistant_message_template"]
        log = out / "diag.log"
        with log.open("w") as fh:
            # The reference renderer, for this diagnosis only; the image's training stack is left as it is.
            subprocess.run(["python", "-m", "pip", "install", "-q", "openai-harmony"], stdout=fh, stderr=subprocess.STDOUT,
                           check=True)  # fmt: skip
            result = subprocess.run(
                ["python", "-c", GPTOSS_DIAG_PROGRAM, model["id"], model["revision"], marker, str(rows)],
                cwd=TRAINING_SCRIPT_DIR, stdout=fh, stderr=subprocess.STDOUT,
            )  # fmt: skip
        lines = [line[5:] for line in log.read_text().splitlines() if line.startswith("DIAG ")]
        if result.returncode != 0 or not lines:
            raise RuntimeError(f"the diagnosis exited {result.returncode}; see diag.log")
        (out / "diag.json").write_text(json.dumps(json.loads(lines[-1]), ensure_ascii=False, indent=2))
        return json.loads(lines[-1])["mean_loss_per_trained_token"]

    return _recorded("train-smoke/gptoss-diag", run, TRAINING_REF, body)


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


# i6pn links containers within one region of one cloud: pinned to "us-east", one rank landed on AWS and its peer on
# OCI and no TCP connection got through. Modal refuses a cloud pin and the region us-east-1 on this account, so the
# placement probe below records whether both ranks share a cloud.
NCCL_REGION = "us-east"
# NCCL across two containers: the training image's aws-ofi-nccl plugin claims the network and has no EFA NIC to use
# on Modal, so the first all-reduce hangs after init (train-smoke nccl, 2026-12-04T14:44Z); the socket transport over
# the i6pn interface is forced. The trainer-to-vLLM weight sync takes the same settings.
I6PN_NCCL_ENV = {"NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "eth1", "NCCL_SOCKET_FAMILY": "AF_INET6",
                 "NCCL_IB_DISABLE": "1"}  # fmt: skip
PROBE_PORT = NCCL_PORT + 1
PROBE_SECONDS = 120


def _placement() -> dict:
    return {key: os.environ.get(f"MODAL_{key.upper()}") for key in ("cloud_provider", "region", "task_id")}


def _serve_probe() -> None:
    """Rank 0's plain TCP listener: accepts one connection and echoes one byte, in a background thread."""
    server = socket.create_server(("::", PROBE_PORT), family=socket.AF_INET6)
    server.settimeout(PROBE_SECONDS + 60)

    def accept() -> None:
        try:
            connection, _ = server.accept()
            with connection:
                connection.sendall(connection.recv(1))
        except OSError:
            pass
        finally:
            server.close()

    threading.Thread(target=accept, daemon=True).start()


def _probe(address: str) -> float:
    """Seconds rank 1 took to reach rank 0 over plain TCP; raises when it cannot within PROBE_SECONDS."""
    start = deadline = time.monotonic()
    deadline += PROBE_SECONDS
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((address, PROBE_PORT), timeout=10) as connection:
                connection.sendall(b"x")
                if connection.recv(1) == b"x":
                    return round(time.monotonic() - start, 2)
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"no TCP connection to [{address}]:{PROBE_PORT} over i6pn within {PROBE_SECONDS}s")


@app.function(
    image=trainer_image,
    gpu="H200",
    secrets=[hf_secret],
    timeout=15 * 60,
    i6pn=True,
    region=NCCL_REGION,
)
def nccl_peer(run: dict, rank: int) -> dict:
    """COLLECTIVE across two containers: rank 0 publishes its i6pn address and placement, rank 1 waits for them,
    checks a plain TCP connection, then both all-reduce."""

    def body(out: Path) -> dict:
        key, own, placement = run["run_name"], _i6pn_address(), _placement()
        report = {"placement": placement}
        if rank == 0:
            _serve_probe()
            rendezvous[key] = {"address": own, "placement": placement}
            address = own
        else:
            deadline = time.monotonic() + 600
            while (peer := rendezvous.get(key)) is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("rank 0 never published its address")
                time.sleep(2)
            address, report["peer_placement"] = peer["address"], peer["placement"]
            (out / "placement.json").write_text(json.dumps(report, indent=2))
            if peer["placement"]["cloud_provider"] != placement["cloud_provider"]:
                raise RuntimeError(f"the ranks landed on two clouds, {placement['cloud_provider']} and "
                                   f"{peer['placement']['cloud_provider']}; i6pn does not cross clouds, relaunch")  # fmt: skip
            report["tcp_seconds"] = _probe(address)
        (out / "placement.json").write_text(json.dumps(report, indent=2))
        # Two containers on one worker share hostname and boot id, NCCL's default host id, so it is made unique.
        env = {**I6PN_NCCL_ENV, "NCCL_DEBUG": "INFO", "NCCL_HOSTID": f"{socket.gethostname()}{own}"}
        log = out / "nccl.log"
        with log.open("w") as fh:
            result = subprocess.run(
                ["python", "-c", NCCL_PROGRAM, str(rank), address, str(NCCL_PORT), str(NCCL_BYTES)],
                stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **env}, timeout=300,
            )  # fmt: skip
        lines = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"rank"')]
        if result.returncode != 0 or not lines or not lines[0]["correct"]:
            raise RuntimeError(f"NCCL all-reduce failed (exit {result.returncode}); see nccl.log")
        return {"address_family": "ipv6", **report, **lines[0]}

    return _recorded(f"train-smoke/nccl-rank{rank}", {**run, "rank": rank}, TRAINING_REF, body)


# Train-split items only, pinned by commit; never an eval item.
TRAIN_ITEMS = (
    "ntimama2/soma-buddy-train",
    "items/sw_syllables_items.jsonl",
    "b60621786f782f3be3c06e4ef47f8bc64b81a00c",
)
SPREAD_PROMPTS = 50
GRPO_SMOKE_PROMPTS = 40  # five optimizer steps of the offline config's 8 groups each
GRPO_SMOKE_STEPS = 5
GRPO_ROLLOUT_PART = "grpo-smoke/rollouts"


def _base_gemma_samples(run: dict, part: str, prompts: int) -> dict:
    """The GRPO config's num_generations base-Gemma replies to each of the first ``prompts`` train items, sampled on
    vLLM at its rollout temperature, one directory per seed."""
    model = _model("ft-gemma")
    config = yaml.safe_load((CONFIGS / "gemma-env-grpo.yaml").read_text())
    repo, path, revision = TRAIN_ITEMS
    lines = Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, token=_hf_token())).read_text()
    items = "".join(lines.splitlines(keepends=True)[:prompts])
    settings = [[config["rollout_temperature"], seed] for seed in range(config["num_generations"])]

    def body(out: Path) -> dict:
        server = _serve(model, model.get("vllm_flags", []), out / "vllm.log")
        try:
            _wait_healthy(server, timeout_s=15 * 60)
            return _run_settings(model, items, out, settings, "vllm")
        finally:
            server.terminate()
            volume.commit()

    return _recorded(part, {**run, "track": "ft-gemma", "model": model, "train_items": TRAIN_ITEMS,
                     "settings": settings}, SERVING_REF, body)  # fmt: skip


def _serving_function(minutes: int):
    return app.function(image=serving_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
                        timeout=minutes * 60)  # fmt: skip


@_serving_function(25)
def reward_spread(run: dict) -> dict:
    """Base-Gemma replies to SPREAD_PROMPTS train items; the reward is computed from the uploaded generations."""
    return _base_gemma_samples(run, "reward-spread/ft-gemma", SPREAD_PROMPTS)


@_serving_function(25)
def grpo_rollouts(run: dict) -> dict:
    """Base-Gemma rollouts for the offline GRPO smoke, standing in for the SFT model's."""
    return _base_gemma_samples(run, GRPO_ROLLOUT_PART, GRPO_SMOKE_PROMPTS)


def offline_grpo_smoke_config(data_path: Path, output_dir: Path) -> dict:
    """The offline GRPO run's config, unchanged in shape, cut to GRPO_SMOKE_STEPS steps on a local dataset."""
    config = yaml.safe_load((CONFIGS / "gemma-offline-grpo.yaml").read_text())
    config.update({
        "dataset": [str(data_path)], "test_size": None, "max_steps": GRPO_SMOKE_STEPS, "warmup_steps": 0,
        "lr_scheduler_type": "constant", "eval_strategy": "no", "save_strategy": "no", "output_dir": str(output_dir),
        "enable_efficiency_metrics": True,
    })  # fmt: skip
    return config


@_gpu_function(40)
def offline_grpo_smoke(run: dict) -> dict:
    """GRPO_SMOKE_STEPS offline GRPO steps on the rollouts part's uploaded generations, each graded by the env reward:
    seconds per step and peak memory. The base model's rollouts stand in for the SFT model's."""

    def body(out: Path) -> dict:
        rollouts = Path(snapshot_download(SPEC["runs"]["repo"], repo_type="dataset", token=_hf_token(),
                                          allow_patterns=[f"runs/{run['run_name']}/{GRPO_ROLLOUT_PART}/*"]))  # fmt: skip
        rollouts /= f"runs/{run['run_name']}/{GRPO_ROLLOUT_PART}"
        data = out / "offline_grpo_rows.jsonl"
        # The grader imports the training stack, which the launcher and control images lack, so it runs here only.
        graded = subprocess.run(["python", "-m", "soma_buddy.offline_grpo_rows", str(rollouts), str(data)],
                                capture_output=True, text=True, check=True)  # fmt: skip
        config = out / "config.yaml"
        config.write_text(yaml.safe_dump(offline_grpo_smoke_config(data, out / "trainer")))
        started = time.monotonic()
        log = out / "train.log"
        with log.open("w") as fh:
            result = subprocess.run(["python", "scripts/training/grpo/offline.py", str(config)],
                                    cwd=TRAINING_SCRIPT_DIR, stdout=fh, stderr=subprocess.STDOUT)  # fmt: skip
        volume.commit()
        summary = step_summary(log_records(log.read_text()))
        del summary["loss_dropped"]  # an RL loss need not fall in five steps
        summary |= {**json.loads(graded.stdout.splitlines()[-1]), "wall_seconds": round(time.monotonic() - started),
                    "stand_in": "base-model rollouts in place of the SFT model's"}  # fmt: skip
        if result.returncode != 0:
            raise RuntimeError(f"offline.py exited {result.returncode}; see train.log")
        return summary

    return _recorded("grpo-smoke/offline-grpo", {**run, "track": "ft-gemma", "model": SPEC["models"]["ft-gemma"],
                     "train_items": TRAIN_ITEMS}, TRAINING_REF, body)  # fmt: skip


def _usd_per_hour() -> float:
    budget = SPEC["plan"]["budget"]
    return budget["rates_usd_per_gpu_hour"]["h200"] * budget["overhead_factor"] * budget["meter_correction"]


def _await_group(group: list[tuple], parts: list[dict], records: list[dict], cap: float, usd_per_hour: float,
                 collective: bool) -> str | None:  # fmt: skip
    """Spawn a group's (name, function, args) parts and wait for all; returns the first failure, if any. The cap,
    counted over every part of the launch, cancels the group at once; a collective's first failure cancels its
    peers, which can no longer succeed, while independent parts all finish."""
    failure = None
    live = [{"part": name, "call": function.spawn(*args), "spawned": time.time(), "ended": None}
            for name, function, args in group]  # fmt: skip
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
    return failure


def _close_launch(run: dict, part: str, parts: list[dict], records: list[dict], cap: float, usd_per_hour: float,
                  failure: str | None) -> list[dict]:  # fmt: skip
    """Write and upload the launch's budget.json; raises the launch's failure after the upload."""
    out = OUT_ROOT / part
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget.json").write_text(json.dumps({
        "cap_usd": cap, "usd_per_gpu_hour": usd_per_hour,
        "estimated_spend_usd": round(estimated_spend(parts, time.time(), usd_per_hour), 2),
        "parts": [{k: p[k] for k in ("part", "spawned", "ended")} for p in parts], "failure": failure,
    }, indent=2))  # fmt: skip
    _upload(out, run["run_name"], part)
    if failure:
        raise RuntimeError(failure)
    return records


def _smoke_items() -> list[dict]:
    return json.loads((CONFIGS / "smoke_items.json").read_text())


# No retries: a rerun of the orchestrator relaunches and re-bills every part.
@app.function(image=control_image, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0)
def orchestrate_training(run: dict, steps: list[str], cap: float) -> list[dict]:
    """Run the smoke steps in order under one spend cap, stopping at the first failure; writes budget.json."""
    usd_per_hour = _usd_per_hour()
    parts, records, failure = [], [], None
    # A step's parts run together; the first failed step ends the launch, the cap ends it at once. Independent parts
    # all finish, while a collective's peers are cancelled at its first failure, since they can no longer succeed.
    groups = (
        [
            (
                False,
                [
                    (f"sft-{t}", SFT_FUNCTIONS[t], (run, _smoke_items()))
                    for t in SFT_FUNCTIONS
                    if "sft" in steps or f"sft-{t}" in steps
                ],
            )
        ]
        if any(step.startswith("sft") for step in steps)
        else []
    )
    if "gptoss-diag" in steps:
        groups.append((False, [("gptoss-diag", gptoss_diag, (run, _smoke_items()))]))
    if "reward-spread" in steps:
        groups.append((False, [("reward-spread", reward_spread, (run,))]))
    if "offline-grpo" in steps:
        groups += [(False, [("grpo-rollouts", grpo_rollouts, (run,))]),
                   (False, [("offline-grpo", offline_grpo_smoke, (run,))])]  # fmt: skip
    if "nccl" in steps:
        groups.append((True, [(f"nccl-rank{r}", nccl_peer, (run, r)) for r in (0, 1)]))
    for collective, group in groups:
        failure = _await_group(group, parts, records, cap, usd_per_hour, collective)
        if failure:
            break
    rendezvous.pop(run["run_name"], None)
    return _close_launch(run, "train-smoke/orchestrator", parts, records, cap, usd_per_hour, failure)


@app.local_entrypoint()
def train_smoke(commit: str, ghrun: str, steps: str = "sft,nccl", cap: float = 20.0) -> None:
    run = _run(commit, ghrun, "train-smoke")
    call = orchestrate_training.spawn(run, steps.split(","), cap)
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201


def full_sft_config(track: str, data_path: Path, output_dir: Path) -> dict:
    """The track's recipe as written, on the SFT rows downloaded at one dataset commit."""
    config = yaml.safe_load((CONFIGS / SFT_CONFIGS[track]).read_text())
    config.update({"dataset": [str(data_path)], "output_dir": str(output_dir)})
    return config


def full_sft_rows(config: dict, family: dict, rows: list[dict]) -> list[dict]:
    """The SFT rows with the reasoning effort the eval renders the family with, where the recipe reads one per row,
    so training and eval share one render."""
    field = config.get("reasoning_effort_field")
    if not field:
        return rows
    return [{**row, field: family["template_kwargs"]["reasoning_effort"]} for row in rows]


def last_checkpoint(output_dir: Path) -> Path:
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    if not checkpoints:
        raise RuntimeError(f"no checkpoint-* under {output_dir}; the recipe saves one per epoch")
    return checkpoints[-1]


def _private_repo(repo: str, repo_type: str) -> HfApi:
    api = HfApi(token=_hf_token())
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type=repo_type).private:
        raise RuntimeError(f"{repo} is public; launches write only to private repos")
    return api


@_gpu_function(FULL_SFT_TIMEOUT_MIN)
def sft_full(run: dict, track: str, data_revision: str) -> dict:
    """Train the track's recipe on the SFT set and push its last epoch's adapter to the track's private adapter repo."""
    runs, model = SPEC["runs"], _model(track)
    adapter_repo = runs["adapter_repos"][track]

    def body(out: Path) -> dict:
        downloaded = hf_hub_download(runs["train_repo"], runs["sft_file"], repo_type="dataset",
                                     revision=data_revision, token=_hf_token())  # fmt: skip
        model_config = hf_hub_download(model["id"], "config.json", revision=model["revision"], token=_hf_token())
        family = require_family(json.loads(Path(model_config).read_text())["model_type"])
        trainer_dir = VOLUME_ROOT / "trainers" / run["run_name"]
        recipe = full_sft_config(track, out / "train.jsonl", trainer_dir)
        rows = [json.loads(line) for line in Path(downloaded).read_text().splitlines()]
        (out / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                 for row in full_sft_rows(recipe, family, rows)))  # fmt: skip
        config = out / "config.yaml"
        config.write_text(yaml.safe_dump(recipe))
        started = time.monotonic()
        log = out / "train.log"
        with log.open("w") as fh:
            result = subprocess.run(["python", "scripts/training/sft.py", str(config)], cwd=TRAINING_SCRIPT_DIR,
                                    stdout=fh, stderr=subprocess.STDOUT)  # fmt: skip
        volume.commit()
        summary = {**step_summary(log_records(log.read_text())), "wall_seconds": round(time.monotonic() - started)}
        if result.returncode != 0:
            raise RuntimeError(f"sft.py exited {result.returncode}; see train.log")
        adapter = last_checkpoint(trainer_dir)
        commit = _private_repo(adapter_repo, "model").upload_folder(
            repo_id=adapter_repo, folder_path=str(adapter),
            commit_message=f"{run['run_name']}: {track} SFT adapter ({adapter.name}), data {data_revision[:8]}",
        )  # fmt: skip
        summary.pop("losses")  # every step's loss stays in train.log
        return {**summary, "checkpoint": adapter.name, "adapter_repo": adapter_repo, "adapter_revision": commit.oid}

    return _recorded(f"full-sft/{track}", {**run, "track": track, "model": model, "data_revision": data_revision},
                     TRAINING_REF, body)  # fmt: skip


def _run_belebele(model: dict, out: Path, seed: int, adapter: str | None) -> dict:
    command = [
        "python", "-m", "soma_buddy.belebele", "--model", model["id"], "--revision", model["revision"],
        "--seed", str(seed), "--report_to=none", "--output_dir", str(out),
        *(["--adapter", adapter] if adapter else []),
    ]  # fmt: skip
    with (out / "belebele.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    return json.loads((out / "belebele.json").read_text())


@app.function(image=training_image, gpu="H200", volumes={str(VOLUME_ROOT): volume}, secrets=[hf_secret],
              timeout=FINAL_EVAL_TIMEOUT_MIN * 60)  # fmt: skip
def final_eval_part(run: dict, track: str, name: str, seed: int, adapter: dict | None, sets: dict[str, str],
                    belebele: bool = False) -> dict:  # fmt: skip
    """The judges' command for one model and seed on each eval set (label -> items; "final" writes where the first
    launch did), then Belebele when asked: the base model, or the base with the adapter merged."""
    model = _model(track)
    temperature = SPEC["prompting"]["sampling"]["temperature"]

    def body(out: Path) -> dict:
        path = (snapshot_download(adapter["repo"], revision=adapter["revision"], token=_hf_token())
                if adapter else None)  # fmt: skip
        results = {}
        try:
            for label, items in sets.items():
                where = out if label == "final" else out / label
                where.mkdir(parents=True, exist_ok=True)
                items_path = where / "items.jsonl"
                items_path.write_text(items)
                run_dir = where / f"t{temperature:g}-seed{seed}"
                run_dir.mkdir(exist_ok=True)
                results[label] = _run_eval(model, items_path, run_dir, seed, "transformers", temperature, path)
                volume.commit()
            if belebele:
                (out / "belebele").mkdir(exist_ok=True)
                results["belebele"] = _run_belebele(model, out / "belebele", seed, path)
            return results
        finally:
            volume.commit()

    return _recorded(f"final-eval/{track}-{name}/seed{seed}", {**run, "track": track, "model": model,
                     "adapter": adapter, "backend": "transformers", "seed": seed, "sets": sorted(sets),
                     "belebele": belebele}, TRAINING_REF, body)  # fmt: skip


@app.function(image=control_image, secrets=[hf_secret], timeout=6 * 60 * 60, retries=0)
def orchestrate_sft_eval(run: dict, track: str, data: str, items: str, seeds: list[int], cap: float) -> list[dict]:
    """The track's SFT beside the base model's eval seeds, then the SFT eval seeds on its adapter, under one spend
    cap; writes budget.json and raises at the first failure."""
    usd_per_hour = _usd_per_hour()
    final = {"final": _items(items, 0, SPEC["data"]["final_file"])}
    parts, records = [], []
    first = [(f"sft-{track}", sft_full, (run, track, data))]
    first += [(f"eval-base-seed{s}", final_eval_part, (run, track, "base", s, None, final)) for s in seeds]
    failure = _await_group(first, parts, records, cap, usd_per_hour, collective=False)
    if not failure:
        trained = next(r["result"] for r in records if r["part"] == f"full-sft/{track}")
        adapter = {"repo": trained["adapter_repo"], "revision": trained["adapter_revision"]}
        second = [(f"eval-sft-seed{s}", final_eval_part, (run, track, "sft", s, adapter, final)) for s in seeds]
        failure = _await_group(second, parts, records, cap, usd_per_hour, collective=False)
    return _close_launch(run, "sft-eval/orchestrator", parts, records, cap, usd_per_hour, failure)


@app.function(image=control_image, secrets=[hf_secret], timeout=6 * 60 * 60, retries=0)
def orchestrate_v2(run: dict, track: str, data: str, items: str, gates: str, v1: dict, seeds: list[int],
                   cap: float) -> list[dict]:  # fmt: skip
    """v2 SFT beside v1 on the fresh gate set and Belebele for base and v1 (first seed), then v2 on the frozen eval,
    the fresh gate set and Belebele (first seed), under one spend cap; writes budget.json, raises at a failure."""
    usd_per_hour = _usd_per_hour()
    final = _items(items, 0, SPEC["data"]["final_file"])
    fresh = _items(gates, 0, SPEC["data"]["gates_file"])
    parts, records = [], []
    first = [(f"sft-{track}", sft_full, (run, track, data))]
    first += [(f"eval-v1-seed{s}", final_eval_part, (run, track, "v1", s, v1, {"gates": fresh}, s == seeds[0]))
              for s in seeds]  # fmt: skip
    first.append(("eval-base-belebele", final_eval_part, (run, track, "base", seeds[0], None, {}, True)))
    failure = _await_group(first, parts, records, cap, usd_per_hour, collective=False)
    if not failure:
        trained = next(r["result"] for r in records if r["part"] == f"full-sft/{track}")
        adapter = {"repo": trained["adapter_repo"], "revision": trained["adapter_revision"]}
        second = [(f"eval-v2-seed{s}", final_eval_part,
                   (run, track, "v2", s, adapter, {"final": final, "gates": fresh}, s == seeds[0])) for s in seeds]  # fmt: skip
        failure = _await_group(second, parts, records, cap, usd_per_hour, collective=False)
    return _close_launch(run, "v2/orchestrator", parts, records, cap, usd_per_hour, failure)


@app.local_entrypoint()
def sft_eval(
    commit: str, ghrun: str, data: str, items: str, seeds: str = "0,1,2", cap: float = 15.0, track: str = "ft-gemma"
) -> None:
    run = _run(commit, ghrun, "sft-eval")
    call = orchestrate_sft_eval.spawn(run, track, data, items, [int(s) for s in seeds.split(",")], cap)
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201


@app.local_entrypoint()
def v2_eval(commit: str, ghrun: str, track: str, data: str, items: str, gates: str, v1_repo: str, v1_revision: str,
            seeds: str = "0,1,2", cap: float = 7.5) -> None:  # fmt: skip
    run = _run(commit, ghrun, "v2")
    v1 = {"repo": v1_repo, "revision": v1_revision}
    call = orchestrate_v2.spawn(run, track, data, items, gates, v1, [int(s) for s in seeds.split(",")], cap)
    print(json.dumps({"run_name": run["run_name"], "function_call_id": call.object_id}))  # noqa: T201
