"""The Belebele regression check: does post-training cost general English or Swahili reading comprehension?

python -m soma_buddy.belebele --model <hub id or path> [--adapter <hub id or path>] --seed 0 --report_to=none
    --output_dir <dir outside the repo>
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoTokenizer

from soma_buddy.backends import CompletionsBackend, TransformersBackend
from soma_buddy.bootstrap import pass_rate_ci
from soma_buddy.eval import resolve_revision, validate_output_dir
from soma_buddy.prompts import extract_answer, load_spec, render_messages, require_family

logger = logging.getLogger(__name__)

LETTERS = "ABCD"
ANSWER = re.compile(r"\(?([A-D])(?:\)|\.|:|\b)")


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """The same n rows for every model and eval seed: drawn once with the spec's sample seed, kept in file order."""
    if n > len(rows):
        raise ValueError(f"asked for {n} rows from a file of {len(rows)}")
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def build_messages(row: dict) -> list[dict]:
    options = "\n".join(f"{letter}. {row[f'mc_answer{i}']}" for i, letter in enumerate(LETTERS, start=1))
    return [
        {
            "role": "user",
            "content": f"{row['flores_passage']}\n\nQuestion: {row['question']}\n{options}\n\n"
            "Answer with the letter of the correct option only.",
        }
    ]


def parse_letter(reply: str) -> str | None:
    """The letter the reply opens with, A to D, bare or in brackets; None when it opens with anything else."""
    match = ANSWER.match(reply.strip())
    return match.group(1) if match else None


def is_correct(row: dict, reply: str) -> bool:
    return parse_letter(reply) == LETTERS[int(row["correct_answer_num"]) - 1]


def load_language(code: str) -> list[dict]:
    spec = load_spec()["regression"]
    path = hf_hub_download("facebook/belebele", f"data/{code}.jsonl", repo_type="dataset", revision=spec["revision"])
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return sample_rows(rows, spec["n_per_language"], spec["sample_seed"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--adapter", default=None, help="Hub id or path of a PEFT adapter merged into --model")
    parser.add_argument("--adapter_revision", default=None, help="commit of --adapter on the Hub; defaults to main")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--report_to", required=True, choices=["none"])
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--endpoint", default="http://localhost:8000/v1")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=32)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    out = validate_output_dir(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    revision = resolve_revision(args.model, args.revision)
    family = require_family(AutoConfig.from_pretrained(args.model, revision=revision).model_type)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    temperature = load_spec()["prompting"]["sampling"]["temperature"]
    rows = [
        (lang, row) for lang, code in load_spec()["regression"]["languages"].items() for row in load_language(code)
    ]
    prompts = [render_messages(tokenizer, build_messages(row), family) for _, row in rows]
    if args.backend == "transformers":
        backend = TransformersBackend(args.model, revision, args.batch_size, args.adapter, args.adapter_revision)
    elif args.adapter:
        raise SystemExit(
            "--adapter merges into the transformers backend only; serve a merged model for --backend vllm"
        )
    else:
        backend = CompletionsBackend(args.endpoint, args.model, args.concurrency)
    raws = backend.generate(tokenizer, prompts, family["stop"], family["max_tokens"], temperature, args.seed)
    backend.close()
    records = []
    for (lang, row), raw in zip(rows, raws, strict=True):
        reply = extract_answer(raw, family)
        records.append({"language": lang, "link": row["link"], "question_number": row["question_number"],
                        "reply": reply, "correct": is_correct(row, reply)})  # fmt: skip
    (out / "belebele.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    summary = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "seed": args.seed,
        "languages": {},
    }
    for lang in load_spec()["regression"]["languages"]:
        rate, low, high = pass_rate_ci([r["correct"] for r in records if r["language"] == lang])
        summary["languages"][lang] = {"accuracy": rate, "ci95": [low, high]}
    (out / "belebele.json").write_text(json.dumps(summary, indent=2))
    logger.info("belebele: %s", json.dumps(summary["languages"]))


if __name__ == "__main__":
    main()
