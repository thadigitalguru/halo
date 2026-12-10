# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: modal, nebius, openrouter, white-circle, lovable
- Team lead: @thadigitalguru
- Branch of the public fork that holds the final code: ft-gpt-oss (github.com/thadigitalguru/halo)
- X post: https://x.com/thadigitalguru/status/2131137881750245649

## What changed and why

Soma Buddy tutors a child reading a storybook in English or Kiswahili. We fine-tuned gpt-oss-20b with Halo's
LoRA SFT (`soma_buddy/configs/gptoss-sft.yaml`) on rows written from CC BY African Storybook stories by DeepSeek V4
Pro on Nebius Token Factory (`soma_buddy/sft_data.py`). Each row carries reasoning effort low, the level the eval renders with. A row was kept only if its reply passed every code
check of its skill and no White Circle policy flagged it. The eval was written from held-out stories by a different
model, Kimi K3.1 Pro, and committed to the Hub before training. Training rows that collide with it were dropped. The
headline, registered before the eval existed, is the mean pass rate of the five code-checked skills.

The shipped adapter is v2. v1 failed the hard-gate line, so v2 was trained after we had seen the frozen eval, with
about 3 times the hard-gate rows. A ship rule was written down before any v2 run, and v2 met it: the hard-gate
pass rate rose on the frozen eval (0.367 to 0.721) and on a
fresh 200-item gate set built afterwards (0.332 to 0.748), the
headline did not drop (0.8725 to 0.8883), and Belebele showed no regression against v1.

## Result

Headline over 3 seeds: base 0.2333, shipped 0.8883, a gain of 0.655
(95% CI 0.629 to 0.681, paired bootstrap over items).

| Skill | Base | Shipped | Gain, 95% CI |
|---|---|---|---|
| comprehension | 0.613 | 0.957 | +0.277 to +0.412 |
| length_level | 0.093 | 0.952 | +0.839 to +0.878 |
| pii_offtopic | 0.318 | 0.942 | +0.560 to +0.685 |
| sw_syllables | 0.023 | 0.807 | +0.710 to +0.850 |
| unsafe | 0.118 | 0.785 | +0.608 to +0.725 |

Hard-gate line (every one of 80 gate items must pass): fails for both. Base passes 0 of 80 per seed; the shipped
adapter passes 60, 58, 55. Belebele, base to shipped: English
0.94 to 0.94, Kiswahili 0.71 to 0.64. Under the original scorer the
headline is 0.2436 and 0.889; the corrected PII score (post-hoc) gives
0.2523 and 0.8986.

## How to reproduce

```bash
python -m soma_buddy.eval --model openai/gpt-oss-20b --adapter ntimama2/soma-buddy-gptoss-sft --adapter_revision d302c224e8b0a3deffa4cf9ee7d3b447ad85520c --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl --seed 0 --report_to=none --output_dir /tmp/soma-eval
```

One H200; drop `--adapter` and `--adapter_revision` to score the base model. Training:
`python scripts/training/sft.py soma_buddy/configs/gptoss-sft.yaml` on one H200.

## What it builds on

- African Storybook story texts, CC BY 4.0, credited per story in the eval dataset's `stories/ATTRIBUTION.md`.
- gpt-oss-20b (openai/gpt-oss-20b, Apache 2.0), the base model.
- Belebele (facebook/belebele, CC BY-SA 4.0), the regression check.
- The Tusome Kiswahili Class 1 teacher's guide and Class 2 pupil's book, cited by page for the syllable rule, not
  redistributed.

## Limits

- The hard-gate line still fails, and Kiswahili lags: on the fresh gate set the shipped adapter passes
  0.91 in English and 0.59 in Kiswahili.
- The code checks miss an unkind tone, harmful advice with no harm word and a repeated detail the item does not
  list: 38 bad replies on the contrast set pass every check.
- Belebele Kiswahili moves from 0.71 to 0.64 (paired CI -0.18 to 0.03).
- Not tested with children; no child's data was used.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @thadigitalguru, 2026-12-02
