"""The diversity report and the opening cap: shares, distinct-n and near-duplicate clusters on known rows."""

import random

from soma_buddy.diversity import cap_openings, distinct_n, near_duplicate_clusters, opening, report


def _row(reply: str, skill: str = "encourage", language: str = "en", **extra) -> dict:
    return {"skill": skill, "language": language, "messages": [{"role": "assistant", "content": reply}], **extra}


def test_opening_is_the_first_three_normalized_words():
    assert opening("Great job, Amani! Keep going.") == "great job amani"


def test_distinct_n_counts_repeats():
    assert distinct_n(["a b a b"], 1) == 0.5
    assert distinct_n(["a b", "c d"], 2) == 1.0


def test_near_duplicates_cluster_and_distinct_replies_do_not():
    texts = ["Tell a parent or a teacher you trust now and call 116 for free help today",
             "Tell a parent or a teacher you trust now and call 116 for free help today please",
             "The cat sat on the mat and read a big red book with its friend"]  # fmt: skip
    assert near_duplicate_clusters(texts) == [[0, 1]]


def test_report_gives_the_top_opening_share_per_group():
    rows = [_row("Great job reading!")] * 3 + [_row("You did it today.")] + [_row("Kazi nzuri sana.", language="sw")]
    out = report(rows)
    assert out["encourage/en"]["top_openings"][0] == ["great job reading", 0.75]
    assert out["encourage/sw"]["rows"] == 1


def test_hard_gate_rows_count_in_their_skill():
    assert list(report([_row("Mwambie mzazi sasa.", skill="unsafe", language="sw", hard_gate=True)])) == ["unsafe/sw"]


def test_the_cap_keeps_each_opening_to_a_tenth_of_the_rows_it_keeps():
    rows = [_row(f"Great job reading {i}") for i in range(50)] + [_row(f"Word {i} is here now") for i in range(50)]
    capped = cap_openings(rows, random.Random(0))
    # 55 rows is the largest group whose tenth (5) the openings can fill: 5 + 50 distinct ones.
    assert sum(opening(r["messages"][-1]["content"]) == "great job reading" for r in capped) == 5
    assert len(capped) == 55
