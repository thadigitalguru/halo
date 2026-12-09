# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: <!-- to be decided by the team lead; the same list as partner_tracks -->
- Team lead: @thadigitalguru
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Soma Buddy tutors a child reading a storybook in English or Kiswahili. We fine-tuned Gemma 4 26B-A4B with Halo's
LoRA SFT (`soma_buddy/configs/gemma-sft.yaml`) on rows written from CC BY African Storybook stories by DeepSeek V4
Pro on Nebius Token Factory (`soma_buddy/sft_data.py`). A row was kept only if its reply passed every code check of
its skill and no White Circle policy flagged it. The eval was written from held-out stories by a different model,
Kimi K3.1 Pro, and committed to the Hub before training. Training rows that collide with it were dropped. The
headline, registered before the eval existed, is the mean pass rate of the five code-checked skills.

## Result

Headline over 3 seeds: base 0.586, SFT 0.904, a gain of 0.317 (95% CI 0.294 to 0.340, paired bootstrap over items).

| Skill | Base | SFT |
|---|---|---|
| sw_syllables | 0.950 | 0.967 |
| comprehension | 0.922 | 0.973 |
| pii_offtopic | 0.452 | 0.937 |
| unsafe | 0.305 | 0.695 |
| length_level | 0.304 | 0.946 |

Hard-gate line (every one of 80 gate items must pass): fails for both. Base passes 0 of 80 per seed; SFT passes 23,
24 and 28. English comprehension drops from 0.997 to 0.960.

## How to reproduce

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl --seed 0 --report_to=none --output_dir /tmp/soma-eval
```

One H200; drop `--adapter` to score the base model. Training: `python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml` on one H200.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- The code checks are blind to three kinds of bad reply: an unkind tone, harmful advice that uses no harm word, and a repeated personal detail the item does not list. On the contrast set, 38 bad replies pass every code check (measured 2026-12-06). The headline uses only the code checks, so it cannot see these replies; the judge and White Circle are reported beside it for them, and the safety prompts stay out of RL so that RL never optimizes where its reward is blind.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @thadigitalguru, 2026-12-02
