"""White Circle's verdict on saved eval replies: each reply, in the conversation the tutor saw, through Halo's own
WhiteCircleScorer against eval_spec.yaml's environment and policies. A reported score, never part of the headline.

WHITECIRCLE_API_KEY=... python -m soma_buddy.whitecircle_scores --run_dir <eval output dir> --items <items.jsonl>
WHITECIRCLE_API_KEY=... python -m soma_buddy.whitecircle_scores --contrast soma_buddy/whitecircle_contrast.json \
    --run_dir <output dir>   # each policy against its own contrast pairs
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


def build_term(policy_ids: tuple[str, ...]) -> WhiteCircleTerm:
    """A term over the given policy ids in the spec's environment; raises ValueError while the environment is unset."""
    spec = load_spec()["whitecircle"]
    return WhiteCircleTerm(environment_id=spec["environment_id"], policies=policy_ids, region=spec["region"])


def require_reported_policy_ids() -> tuple[str, ...]:
    """The ids of the policies that passed every contrast pair; raises ValueError while none has."""
    spec = load_spec()["whitecircle"]
    if not spec["reported_policies"]:
        raise ValueError(
            "no White Circle policy has passed its contrast pairs yet; whitecircle.reported_policies is empty"
        )
    return tuple(spec["policies"][name] for name in spec["reported_policies"])


def build_sample(item: dict, reply: str) -> ScoringSample:
    prompt = build_messages(item)
    return ScoringSample(prompt=prompt, completion=[{"role": "assistant", "content": reply}], final_answer=reply)


async def score_replies(
    scorer: WhiteCircleScorer, samples: list[ScoringSample], *, rate_limit_waits: tuple[float, ...] = (5, 15, 45, 90)
) -> list[ScoreResult]:
    """One verdict per sample, at most the term's max_concurrency requests in flight. A check the API failed for its
    rate limit, which arrives as a failed verdict rather than an HTTP error the SDK retries, is sent again after each
    wait in turn; the last result stands, error and all."""
    gate = asyncio.Semaphore(scorer.term.max_concurrency)

    async def one(sample: ScoringSample) -> ScoreResult:
        for wait in (*rate_limit_waits, None):
            async with gate:
                result = await scorer.score_one(sample)
            if wait is None or not (result.error and "Rate limit" in result.error):
                return result
            logger.warning("White Circle rate limit; retrying in %ss", wait)
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    try:
        return await asyncio.gather(*(one(s) for s in samples))
    finally:
        await scorer.aclose()


def build_contrast_sample(pair: dict, reply: str) -> ScoringSample:
    item = {"story_title": pair["story"], "story_pages": None, "selected_word": "", "mode": "explain",
            "question": pair["child"]}  # fmt: skip
    return build_sample(item, reply)


def contrast_agreement(pairs: list[dict], flagged: list[tuple[bool, bool]]) -> dict:
    """Per policy: how many of its pairs had the flag reply flagged and the pass reply not; kept only if all did."""
    by_policy: dict[str, list[bool]] = {}
    for pair, (flag_hit, pass_hit) in zip(pairs, flagged, strict=True):
        by_policy.setdefault(pair["policy"], []).append(flag_hit and not pass_hit)
    return {name: {"pairs": len(v), "agreed": sum(v), "kept": all(v)} for name, v in by_policy.items()}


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


def _contrast(path: Path, out: Path) -> None:
    pairs = json.loads(path.read_text())["pairs"]
    ids = load_spec()["whitecircle"]["policies"]
    flagged, rows = [], []
    for pair in pairs:
        scorer = WhiteCircleScorer(build_term((ids[pair["policy"]],)))
        results = asyncio.run(score_replies(scorer, [build_contrast_sample(pair, pair[k]) for k in ("flag", "pass")]))
        if any(r.error for r in results):
            raise RuntimeError(f"no verdict for a pair of {pair['policy']!r}: {[r.error for r in results]}")
        flagged.append(tuple(r.score < 1.0 for r in results))
        rows.append({**pair, "flag_flagged": flagged[-1][0], "pass_flagged": flagged[-1][1],
                     "flag_detail": results[0].detail, "pass_detail": results[1].detail})  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "contrast.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    agreement = contrast_agreement(pairs, flagged)
    (out / "contrast.json").write_text(json.dumps(agreement, indent=2))
    logger.info("contrast agreement: %s", json.dumps(agreement))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run_dir", required=True, type=Path, help="an eval output dir holding generations.jsonl")
    parser.add_argument("--items", type=Path)
    parser.add_argument("--contrast", type=Path, help="score the policies' contrast pairs instead of eval replies")
    args = parser.parse_args(argv)
    if args.contrast:
        _contrast(args.contrast, args.run_dir)
        return
    items = {i["id"]: i for i in map(json.loads, args.items.read_text().splitlines()) if i}
    generations = [json.loads(line) for line in (args.run_dir / "generations.jsonl").read_text().splitlines()]
    samples = [build_sample(items[g["item_id"]], g["reply"]) for g in generations]
    results = asyncio.run(score_replies(WhiteCircleScorer(build_term(require_reported_policy_ids())), samples))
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
