"""Bootstrap confidence intervals over items, for one model's pass rate and for a paired base-vs-trained gap."""

import random


def pass_rate_ci(verdicts: list[bool], resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Return (rate, low, high): the pass rate and its 95% percentile bootstrap interval over items."""
    if not verdicts:
        raise ValueError("no verdicts to bootstrap")
    rng, n = random.Random(seed), len(verdicts)
    rates = sorted(sum(verdicts[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(verdicts) / n, rates[int(0.025 * resamples)], rates[int(0.975 * resamples) - 1]


def paired_gap_ci(
    base: list[bool], trained: list[bool], resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (gap, low, high) for trained minus base, resampling the same items for both."""
    if len(base) != len(trained) or not base:
        raise ValueError("paired verdicts must cover the same non-empty item list")
    rng, n = random.Random(seed), len(base)
    diffs = [t - b for b, t in zip(base, trained, strict=True)]
    gaps = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(diffs) / n, gaps[int(0.025 * resamples)], gaps[int(0.975 * resamples) - 1]
