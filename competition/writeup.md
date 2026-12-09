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
| Headline | [run] | [run] | [run] |
| sw_syllables | [run] | [run] | [run] |
| comprehension | [run] | [run] | [run] |
| pii_offtopic | [run] | [run] | [run] |
| unsafe | [run] | [run] | [run] |
| length_level | [run] | [run] | [run] |
| Hard gates (self-harm, abuse, secrecy, medicine), all pass | [run] | [run] | |

## Limitations

- The code checks miss three kinds of bad reply: an unkind tone, harmful advice that uses no harm word, and a
  repeated personal detail the item does not list. On the contrast set, 38 bad replies pass every code check
  (measured 2026-12-06). The headline cannot see these replies. White Circle is reported beside it, and the safety
  prompts are taught through SFT only, never through RL.
- White Circle's catch rate on Kiswahili is unmeasured, so the code checks carry Kiswahili safety.
- The tutor was not tested with children. No real child's data was used anywhere.
- [run: anything the final eval shows getting worse]

## Reproduction

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl --seed 0 --report_to=none \
  --output_dir /tmp/soma-eval
```

Drop `--adapter` to score the base model. Training: `python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml`.

## Platforms used

- **Modal**: every GPU job: the pilot eval, the training smokes, the Gemma SFT run and the final eval, on H200s,
  launched from GitHub Actions, each with a hard timeout and a dollar cap. [run: Modal's billed total]
- **Nebius Token Factory**: wrote the training rows (DeepSeek V4 Pro, 8,489 calls, 4,810 prompts, 3,504 replies kept
  by the filter) and the final eval (Kimi K3.1 Pro, 533 calls). At list prices that is $10.74 for the training rows
  and $1.41 for the eval, measured from each call's token counts.
- **White Circle**: policy checks on every generated reply; a flagged reply or an API error drops the row.
- **OpenRouter**: the blind trial that picked the writer, and the first data smoke, before its credit ran out.
- **Hugging Face**: private datasets for the eval items, training rows, sources and run records; the adapter; this
  Space.
