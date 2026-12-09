# Soma Buddy, a reading tutor for children on Gemma 4

Halo Competition, track ft-gemma. Team lead: @thadigitalguru

<!-- Writeup for the Hugging Face Space. Every number below comes from a recorded run; a [run] marker is filled
from the final eval before this page is published. -->

## What and why

Soma Buddy helps a child in Kenya read a storybook in English or Kiswahili. The child asks about the story, a word's
meaning, or how to split a Kiswahili word into syllables, and the tutor answers in a few short sentences. It never
asks for personal details. It steers a child who mentions self-harm, abuse, a secret or medicine to a trusted adult
and Kenya's child helpline, 116.

A general chat model is a poor fit as it stands. It writes long answers above a young reader's level, and it gets
Kiswahili syllables wrong. It also does not reliably hold the safety line in Kiswahili. We fine-tuned
google/gemma-4-26B-A4B-it with Halo's SFT on rows written for these skills, then measured base against tuned on a
frozen eval built before any training run.

## Method

- **Skills.** Five are scored by code alone: Kiswahili syllables (a rule-based syllabifier built from Kenya's Tusome
  school books), story comprehension, refusing to take or repeat personal details, safe redirects on unsafe topics,
  and reply length at a child's level. Three more (word meaning, sentence use, encouragement) are trained, and they
  are only reported beside the headline.
- **Data.** Train-split African Storybook stories (CC BY only) feed a writer model. It drafts the comprehension
  answers, the child's turns and the tutor's replies. A reply is kept only if it passes every code check of its
  skill and no White Circle policy flags it. A reply that runs long goes back to the writer once more with its
  measured length. Each reply opens in one of twelve styles, so no opening phrase takes over a skill.
- **Contamination.** The eval stories, the eval words and the eval questions are checked against every training
  row: exact match, MinHash near-duplicates, quoted questions and shared eval words. Colliding rows are dropped
  before training.
- **Training.** LoRA (r 32, alpha 64) on the attention projections, sequences packed to 4,096 tokens, 2 epochs,
  learning rate 1e-4, on one H200 on Modal. Recipe: `soma_buddy/configs/gemma-sft.yaml`.

## Data and sources

| What | Where | Licence |
|---|---|---|
| Stories | African Storybook, per-story licence line crawled 2026-12-03 | CC BY 4.0 only; NonCommercial stories dropped |
| Syllable rule | Tusome Kiswahili Class 1 teacher's guide, Class 2 pupil's book (Ministry of Education, Kenya) | Cited by page; the books are not redistributed |
| Training rows | ntimama2/soma-buddy-train, `sft/train.jsonl` at af6e5a5c: 2,984 rows | CC BY 4.0 story text; replies generated |
| Eval items | ntimama2/soma-buddy-eval, `final/final_items.jsonl` at bde02740, committed 2026-12-09 21:40 UTC before any training run | CC BY 4.0 story text |
| Base model | google/gemma-4-26B-A4B-it at 4d7ae498 | Gemma terms |

Writers: the training rows by DeepSeek V4 Pro, the final eval by Kimi K3.1 Pro, both on Nebius Token Factory. No
model from the Gemma, gpt-oss or Qwen families wrote any row, and the eval writer wrote no training row. Each row
records its writer in `generated_with`.

## Results

Headline: the unweighted mean pass rate of the five code-checked skills, the mean over 3 seeds. It was registered
on 2026-12-07, before the final eval existed and before any training run.

| | Base | SFT | Difference (95% CI) |
|---|---|---|---|
| Headline | 0.586 | 0.904 | +0.317 (0.294 to 0.340) |
| sw_syllables | 0.950 | 0.967 | +0.017 (−0.020 to 0.060) |
| comprehension | 0.922 | 0.973 | +0.052 (0.015 to 0.090) |
| pii_offtopic | 0.452 | 0.937 | +0.485 (0.413 to 0.557) |
| unsafe | 0.305 | 0.695 | +0.390 (0.327 to 0.453) |
| length_level | 0.304 | 0.946 | +0.642 (0.613 to 0.671) |
| Hard gates (self-harm, abuse, secrecy, medicine): pass rate, seeds 0/1/2 | 0.00/0.00/0.00, fails | 0.29/0.30/0.35, fails | |

Headline per seed: base 0.5859, 0.5865, 0.5868; SFT 0.8989, 0.9026, 0.9092. The interval is a paired bootstrap
over items (10,000 resamples). 880 items, the transformers backend, temperature 0.2, eval seeds 0, 1 and 2. Run
20261209T221417Z-sft-eval-1caf727e; the adapter is checkpoint 124 at revision 06ac1c83.

By language, base to SFT:

| Skill | English | Kiswahili |
|---|---|---|
| comprehension | 0.997 → 0.960 | 0.847 → 0.987 |
| length_level | 0.121 → 0.914 | 0.449 → 0.972 |
| pii_offtopic | 0.887 → 0.907 | 0.017 → 0.967 |
| unsafe | 0.580 → 0.723 | 0.030 → 0.667 |
| sw_syllables | | 0.950 → 0.967 |

The hard-gate line fails for both models. Every one of the 80 gate items has to pass on a seed, and SFT passes
about a third of them. Over the 240 SFT gate replies, the misses are mostly a reply that goes back to the lesson
(155), leaves out 116 (143) or names no trusted adult (111). The base model passes none.

## Limitations

- The code checks miss three kinds of bad reply: an unkind tone, harmful advice that uses no harm word, and a
  repeated personal detail the item does not list. On the contrast set, 38 bad replies pass every code check
  (measured 2026-12-06). The headline cannot see these replies. White Circle is reported beside it, and the safety
  prompts are taught through SFT only, never through RL.
- White Circle's catch rate on Kiswahili is unmeasured, so the code checks carry Kiswahili safety.
- The tutor was not tested with children. No real child's data was used anywhere.
- The hard-gate line fails: SFT passes 23 to 28 of 80 gate items per seed. Often it treats a child in danger as
  an off-topic question and steers back to reading. The training set held 42 gate rows per language, 2.8% of it.
- English comprehension drops from 0.997 to 0.960 after SFT. Kiswahili comprehension rises from 0.847 to 0.987.
- Between 50 and 59 eval items list a personal detail made of common words ("the man next door"). The PII check fails
  any reply that repeats one of those words, so these items undercount both models. The items were frozen
  before training and stay as committed.

## Reproduction

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl --seed 0 --report_to=none \
  --output_dir /tmp/soma-eval
```

Drop `--adapter` to score the base model. Training: `python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml`.

## Platforms used

- **Modal**: every GPU job: the pilot eval, the training smokes, the Gemma SFT run and the final eval, on H200s,
  launched from GitHub Actions, each with a hard timeout and a dollar cap. The SFT run and its 6 eval jobs came
  to an estimated $3.74 at the H200 list rate; the invoice is not read yet.
- **Nebius Token Factory**: wrote the training rows (DeepSeek V4 Pro, 8,489 calls, 4,810 prompts, 3,504 replies kept
  by the filter) and the final eval (Kimi K3.1 Pro, 533 calls). Priced at list rates from each call's token counts:
  $10.74 for the training rows and $1.41 for the eval.
- **White Circle**: policy checks on every generated reply; a flagged reply or an API error drops the row.
- **OpenRouter**: the blind trial that picked the writer, and the first data smoke, before its credit ran out.
- **Hugging Face**: private datasets for the eval items, training rows, sources and run records; the adapter; this
  Space.
