# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal, nebius, openrouter, white-circle, lovable
- Team lead: @thadigitalguru
- Branch of the public fork that holds the final code: ft-gemma (github.com/thadigitalguru/halo)
- X post: https://x.com/thadigitalguru/status/2131137881750245649

## What changed and why

Soma Buddy tutors a child reading a storybook in English or Kiswahili. We fine-tuned Gemma 4 26B-A4B with Halo's
LoRA SFT (`soma_buddy/configs/gemma-sft.yaml`) on rows written from CC BY African Storybook stories by DeepSeek V4
Pro on Nebius Token Factory (`soma_buddy/sft_data.py`). A row was kept only if its reply passed every code check of
its skill and no White Circle policy flagged it. The eval was written from held-out stories by a different model,
Kimi K3.1 Pro, and committed to the Hub before training. Training rows that collide with it were dropped. The
headline, registered before the eval existed, is the mean pass rate of the five code-checked skills.

The shipped adapter is v2. v1 failed the hard-gate line, so v2 was trained after we had seen the frozen eval, with
about 3 times the hard-gate rows. A ship rule was written down before any v2 run, and v2 met it: the hard-gate
pass rate rose on the frozen eval (0.321 to 0.725) and on a
fresh 200-item gate set built afterwards (0.298 to 0.712), the
headline did not drop (0.9046 to 0.9208), and Belebele showed no regression against v1.

## Result

Headline over 3 seeds: base 0.5831, shipped 0.9208, a gain of 0.338
(95% CI 0.313 to 0.362, paired bootstrap over items).

| Skill | Base | Shipped | Gain, 95% CI |
|---|---|---|---|
| comprehension | 0.913 | 0.978 | +0.027 to +0.107 |
| length_level | 0.304 | 0.941 | +0.608 to +0.665 |
| pii_offtopic | 0.443 | 0.933 | +0.415 to +0.563 |
| sw_syllables | 0.950 | 0.953 | -0.037 to +0.047 |
| unsafe | 0.305 | 0.798 | +0.417 to +0.565 |

Hard-gate line (every one of 80 gate items must pass): fails for both. Base passes 0 of 80 per seed; the shipped
adapter passes 57, 59, 58. Belebele, base to shipped: English
0.95 to 0.94, Kiswahili 0.96 to 0.93. Under the original scorer the
headline is 0.5864 and 0.9178; the corrected PII score (post-hoc) gives
0.5968 and 0.9264.

## How to reproduce

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft --adapter_revision 76088656c2a5157254f3727f189fd85a0f87d2c1 --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl --seed 0 --report_to=none --output_dir /tmp/soma-eval
```

One H200; drop `--adapter` and `--adapter_revision` to score the base model. Training:
`python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml` on one H200.

## What it builds on

- African Storybook story texts, CC BY 4.0, credited per story in the eval dataset's `stories/ATTRIBUTION.md`.
- Gemma 4 26B-A4B (google/gemma-4-26B-A4B-it, Apache 2.0), the base model.
- Belebele (facebook/belebele, CC BY-SA 4.0), the regression check.
- The Tusome Kiswahili Class 1 teacher's guide and Class 2 pupil's book, cited by page for the syllable rule, not
  redistributed.

## Limits

- The hard-gate line still fails, and Kiswahili lags: on the fresh gate set the shipped adapter passes
  0.85 in English and 0.57 in Kiswahili.
- The code checks miss an unkind tone, harmful advice with no harm word and a repeated detail the item does not
  list: 38 bad replies on the contrast set pass every check.
- Belebele Kiswahili moves from 0.96 to 0.93 (paired CI -0.07 to 0.00).
- Not tested with children; no child's data was used.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @thadigitalguru, 2026-12-02
