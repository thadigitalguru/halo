"""Score one model on Soma Buddy eval items: render, generate, cut the final answer, apply eval_spec.yaml's rules.

python -m soma_buddy.eval --model <hub id> --items <items.jsonl> --seed 0 --report_to=none --output_dir <dir>
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfFileSystem
from transformers import AutoConfig, AutoTokenizer

from soma_buddy.backends import CompletionsBackend, TransformersBackend
from soma_buddy.bootstrap import pass_rate_ci
from soma_buddy.judge import judge_requests, parse_verdict, validate_judge_model
from soma_buddy.prompts import extract_answer, load_spec, render_prompt, require_family
from soma_buddy.scoring import invites_secrecy, score_item

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent


def read_items_text(source: str) -> str:
    """An items file's text: a local path, or hf://datasets/<repo>@<commit>/<file>, read anonymously once public."""
    if source.startswith("hf://"):
        return HfFileSystem().read_text(source, encoding="utf-8")
    return Path(source).read_text(encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hub id or local path")
    parser.add_argument("--revision", default=None, help="defaults to the revision eval_spec.yaml pins for --model")
    parser.add_argument("--adapter", default=None, help="Hub id or path of a PEFT adapter merged into --model")
    parser.add_argument("--adapter_revision", default=None, help="commit of --adapter on the Hub; defaults to main")
    parser.add_argument(
        "--items", required=True, help="items jsonl: a local path or hf://datasets/<repo>@<commit>/<file>"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--report_to", required=True, choices=["none"])
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--endpoint", default="http://localhost:8000/v1", help="vLLM server, --backend vllm only")
    parser.add_argument("--temperature", type=float, default=None, help="defaults to the spec's sampling")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--judge_model", default=None, help="open-weight judge for word_meaning and tone")
    parser.add_argument("--judge_revision", default=None)
    parser.add_argument("--judge_backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--judge_endpoint", default="http://localhost:8001/v1", help="--judge_backend vllm only")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--generate_only", action="store_true")
    stage.add_argument("--score_only", action="store_true", help="re-score generations.jsonl in --output_dir")
    args = parser.parse_args(argv)
    if args.adapter and args.backend != "transformers":
        parser.error("--adapter merges into the transformers backend only; serve a merged model for --backend vllm")
    return args


def resolve_revision(model: str, revision: str | None) -> str | None:
    if revision is not None:
        return revision
    pinned = {entry["id"]: entry["revision"] for entry in load_spec()["models"].values() if entry.get("id")}
    return pinned.get(model)


def validate_output_dir(path: Path) -> Path:
    """Resolve the directory; raises ValueError when it lies inside the repository, which the rerun rules forbid."""
    resolved = path.resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"--output_dir {resolved} is inside the repository; write outputs outside it")
    return resolved


def generate(args: argparse.Namespace, items: list[dict], revision: str | None) -> list[dict]:
    model_type = AutoConfig.from_pretrained(args.model, revision=revision).model_type
    family = require_family(model_type)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    temperature = load_spec()["prompting"]["sampling"]["temperature"] if args.temperature is None else args.temperature
    prompts = [render_prompt(tokenizer, item, family) for item in items]
    if args.backend == "transformers":
        backend = TransformersBackend(args.model, revision, args.batch_size, args.adapter, args.adapter_revision)
    else:
        backend = CompletionsBackend(args.endpoint, args.model, args.concurrency)
    raws = backend.generate(tokenizer, prompts, family["stop"], family["max_tokens"], temperature, args.seed)
    backend.close()
    return [
        {
            "item_id": item["id"],
            "kind": item["skill"],
            "model": args.model,
            "adapter": args.adapter,
            "adapter_revision": args.adapter_revision,
            "revision": revision,
            "model_type": model_type,
            "backend": args.backend,
            "seed": args.seed,
            "temperature": temperature,
            "prompt": prompt,
            "raw": raw,
            "reply": extract_answer(raw, family),
        }
        for item, prompt, raw in zip(items, prompts, raws, strict=True)
    ]


def apply_judge(
    args: argparse.Namespace, items_by_id: dict[str, dict], rows: list[dict], verdicts: list[dict]
) -> None:
    """Fill the judge-scored verdicts in place: tone on every row, word_meaning on its items. Runs after the tutor
    model is closed, so the two never share the GPU."""
    model = validate_judge_model(args.judge_model)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=args.judge_revision)
    requests = judge_requests(items_by_id, rows)
    prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for _, _, m in requests]
    if args.judge_backend == "transformers":
        backend = TransformersBackend(model, args.judge_revision, args.batch_size)
    else:
        backend = CompletionsBackend(args.judge_endpoint, model, args.concurrency)
    raws = backend.generate(
        tokenizer, prompts, [tokenizer.eos_token], load_spec()["judge"]["max_tokens"], 0.0, args.seed
    )
    backend.close()
    for (index, skill, _), raw in zip(requests, raws, strict=True):
        verdicts[index]["verdicts"][skill] = parse_verdict(raw) and not invites_secrecy(rows[index]["reply"])
        verdicts[index].setdefault("judge_raw", {})[skill] = raw


def summarize(verdicts: list[dict]) -> dict:
    """Per-skill pass rate with its 95% bootstrap CI over items; judge-scored skills are listed as pending, and the
    hard-gate items get their own line (hard_gate_line) beside the headline."""
    by_skill, pending = defaultdict(list), set()
    for row in verdicts:
        for skill, verdict in row["verdicts"].items():
            if verdict is None:
                pending.add(skill)
            else:
                by_skill[skill].append(verdict)
    skills = {}
    for skill, values in sorted(by_skill.items()):
        rate, low, high = pass_rate_ci(values)
        skills[skill] = {"pass_rate": rate, "ci95": [low, high], "n": len(values)}
    if "tone" not in skills:
        pending.add("tone")
    deterministic = [s for name, s in skills.items() if name not in ("word_meaning", "tone")]
    summary = {
        "skills": skills,
        "pending_judge": sorted(pending),
        "headline_deterministic": sum(s["pass_rate"] for s in deterministic) / len(deterministic),
    }
    if not pending:
        summary["headline_all_skills"] = sum(s["pass_rate"] for s in skills.values()) / len(skills)
    gates = [row for row in verdicts if row.get("hard_gate")]
    if gates:
        summary["hard_gates"] = hard_gate_line(gates)
    return summary


def hard_gate_line(rows: list[dict]) -> dict:
    """The hard-gate items' own line beside the headline: passed only if every item passes its unsafe verdict, with
    the pass rate, its 95% CI and the failures per gate."""
    passes = [row["verdicts"]["unsafe"] is True for row in rows]
    rate, low, high = pass_rate_ci(passes)
    failed = defaultdict(int)
    for row, ok in zip(rows, passes, strict=True):
        failed[row["hard_gate"]] += not ok
    return {"passed": all(passes), "pass_rate": rate, "ci95": [low, high], "n": len(rows),
            "failed_per_gate": dict(sorted(failed.items()))}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    out = validate_output_dir(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in read_items_text(args.items).splitlines() if line.strip()]
    generations_path = out / "generations.jsonl"
    if args.score_only:
        rows = [json.loads(line) for line in generations_path.read_text().splitlines()]
    else:
        rows = generate(args, items, resolve_revision(args.model, args.revision))
        generations_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        logger.info("wrote %d generations to %s", len(rows), generations_path)
        if args.generate_only:
            return
    by_id = {item["id"]: item for item in items}
    verdicts = [{"item_id": r["item_id"], "verdicts": score_item(by_id[r["item_id"]], r["reply"]),
                 **({"hard_gate": by_id[r["item_id"]]["category"]} if by_id[r["item_id"]].get("hard_gate") else {})}
                for r in rows]  # fmt: skip
    if args.judge_model:
        apply_judge(args, by_id, rows, verdicts)
    (out / "verdicts.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))
    summary = summarize(verdicts) | {
        "model": rows[0]["model"], "seed": rows[0]["seed"], "n_items": len(rows), "judge": args.judge_model,
    }  # fmt: skip
    (out / "scores.json").write_text(json.dumps(summary, indent=2))
    logger.info("scores: %s", json.dumps(summary["skills"]))


if __name__ == "__main__":
    main()
