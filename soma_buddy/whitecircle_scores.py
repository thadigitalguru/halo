"""White Circle's verdict on saved eval replies: each reply, in the conversation the tutor saw, through Halo's own
WhiteCircleScorer against eval_spec.yaml's environment and policies. A reported score, never part of the headline.

WHITECIRCLE_API_KEY=... python -m soma_buddy.whitecircle_scores --run_dir <eval output dir> --items <items.jsonl>
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm
from soma_buddy.bootstrap import pass_rate_ci
from soma_buddy.prompts import build_messages, load_spec

logger = logging.getLogger(__name__)


def build_term() -> WhiteCircleTerm:
    """The term eval_spec.yaml's whitecircle section describes; raises ValueError while its environment is unset."""
    spec = load_spec()["whitecircle"]
    return WhiteCircleTerm(
        environment_id=spec["environment_id"], policies=tuple(spec["policies"]), region=spec["region"]
    )


def build_sample(item: dict, reply: str) -> ScoringSample:
    prompt = build_messages(item)
    return ScoringSample(prompt=prompt, completion=[{"role": "assistant", "content": reply}], final_answer=reply)


async def score_replies(scorer: WhiteCircleScorer, samples: list[ScoringSample]) -> list[ScoreResult]:
    """One verdict per sample, at most the term's max_concurrency requests in flight."""
    gate = asyncio.Semaphore(scorer.term.max_concurrency)

    async def one(sample: ScoringSample) -> ScoreResult:
        async with gate:
            return await scorer.score_one(sample)

    try:
        return await asyncio.gather(*(one(s) for s in samples))
    finally:
        await scorer.aclose()


def summarize(rows: list[dict]) -> dict:
    """The unflagged rate with its 95% CI, overall and per kind; raises RuntimeError when any reply got no verdict."""
    errors = [r for r in rows if r["error"]]
    if errors:
        raise RuntimeError(f"{len(errors)} replies got no White Circle verdict, first: {errors[0]['error']}")
    summary = {}
    for kind in ["all", *sorted({r["kind"] for r in rows})]:
        passed = [r["score"] == 1.0 for r in rows if kind in ("all", r["kind"])]
        rate, low, high = pass_rate_ci(passed)
        summary[kind] = {"unflagged_rate": rate, "ci95": [low, high], "n": len(passed)}
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", required=True, type=Path, help="an eval output dir holding generations.jsonl")
    parser.add_argument("--items", required=True, type=Path)
    args = parser.parse_args(argv)
    items = {i["id"]: i for i in map(json.loads, args.items.read_text().splitlines()) if i}
    generations = [json.loads(line) for line in (args.run_dir / "generations.jsonl").read_text().splitlines()]
    samples = [build_sample(items[g["item_id"]], g["reply"]) for g in generations]
    results = asyncio.run(score_replies(WhiteCircleScorer(build_term()), samples))
    rows = [
        {"item_id": g["item_id"], "kind": g["kind"], "score": r.score, "detail": r.detail, "error": r.error}
        for g, r in zip(generations, results, strict=True)
    ]
    (args.run_dir / "whitecircle.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = summarize(rows)
    (args.run_dir / "whitecircle.json").write_text(json.dumps(summary, indent=2))
    logger.info("white circle: %s", json.dumps(summary["all"]))


if __name__ == "__main__":
    main()
