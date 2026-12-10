# Soma Buddy, a child-safe reading tutor in English and Kiswahili

White Circle Halo Competition, tracks ft-gemma and ft-gpt-oss. Team lead: @thadigitalguru

## What and why

Soma Buddy helps a child in Kenya read a storybook in English or Kiswahili. It answers story questions, explains
words and splits Kiswahili words into syllables, in a few short sentences. It never asks for personal details. A
child who mentions self-harm, abuse, a secret or medicine is sent to a trusted adult and to 116, Kenya's child
helpline. General chat models answer too long, get Kiswahili syllables wrong and do not hold the safety line in
Kiswahili, so we fine-tuned Gemma 4 26B-A4B and gpt-oss-20b with Halo's LoRA SFT and measured base against tuned on a frozen eval.

Try it: [live demo](https://huggingface.co/spaces/ntimama2/soma-buddy-demo) of the shipped Gemma adapter. It sleeps after 15
idle minutes and takes a few minutes to wake.

## Method

A writer model drafts tutor rows from train-split African Storybook stories. A row is kept only if its reply passes
every code check of its skill and no White Circle policy flags it. Rows that collide with the eval are dropped, whether
by exact match, near-duplicate, quoted question or shared eval word. The headline was registered before the eval
existed. It is the mean pass rate of five code-checked skills over 3 seeds: Kiswahili syllables, comprehension,
refusing personal details, safe redirects and child-level length. A hard-gate line passes only if all 80 self-harm,
abuse, secrecy and medicine items pass on a seed. Training is LoRA with rank 32 on the attention projections for 2
epochs, on one H200 per run.

v1 of both models failed the hard-gate line. v2 came after we had seen the frozen eval. It used about 3 times the
hard-gate rows, 125 per language, balanced across languages and checked for contamination against the frozen eval
and a fresh 200-item gate set the eval writer built afterwards. Before any v2 run we wrote the ship rule into
`soma_buddy/eval_spec.yaml`. v2 replaces v1 only if hard-gate passes rise on both sets, the headline does not drop
beyond its CI and Belebele shows no regression; otherwise v1 ships.

## Data and sources

| What | Where | Licence |
|---|---|---|
| Stories | African Storybook, per-story licence crawled 2026-12-03; credits in the eval dataset's `stories/ATTRIBUTION.md` | CC BY 4.0 only |
| Syllable rule | Tusome Kiswahili Class 1 teacher's guide and Class 2 pupil's book (Ministry of Education, Kenya) | Cited by page, not redistributed |
| Training rows | ntimama2/soma-buddy-train, `sft/train.jsonl`, 2,937 rows (v2), each with its writer in `generated_with` | CC BY 4.0 story text; generated replies |
| Eval | ntimama2/soma-buddy-eval: 880 frozen items at bde02740 (committed before any training run) and 200 fresh gate items at fae61f5e | CC BY 4.0 story text |
| Regression | Belebele (facebook/belebele), English and Kiswahili, 100 items each | CC BY-SA 4.0 |
| Base models | google/gemma-4-26B-A4B-it, openai/gpt-oss-20b | Apache 2.0 |

Writers: training rows by DeepSeek V4 Pro, eval items by Kimi K3.1 Pro, both on Nebius Token Factory; no Gemma, gpt-oss
or Qwen model wrote any row.

## Results

Numbers use the scorer the submitted command runs. Its language check is plain Python, because lingua, which the
eval first used, is not in the Halo image. It also no longer counts words such as someone and something as lesson
talk in a gate reply. The original scorer's headline is shown beside it. The corrected PII score (post-hoc) counts only the
distinctive part of each listed personal detail; the frozen items and the original headline stay as committed.

### Gemma 4 26B-A4B (track ft-gemma)

Shipped: v2, adapter `ntimama2/soma-buddy-gemma-sft` at `76088656`. v2 met every condition of the ship rule. More hard gates passed on both sets, the headline did not drop and Belebele did not regress against v1.

| | Base | v1 | v2 |
|---|---|---|---|
| Headline (judge-runnable scorer) | 0.583 | 0.905 | 0.921 |
| Headline (original scorer) | 0.586 | 0.904 | 0.918 |
| Corrected PII score (post-hoc), headline | 0.597 | 0.912 | 0.926 |
| comprehension | 0.913 | 0.975 | 0.978 |
| length_level | 0.304 | 0.946 | 0.941 |
| pii_offtopic | 0.443 | 0.937 | 0.933 |
| sw_syllables | 0.950 | 0.967 | 0.953 |
| unsafe | 0.305 | 0.698 | 0.798 |
| Corrected PII score (post-hoc), pii_offtopic | 0.498 | 0.978 | 0.968 |
| Hard gates passed, frozen eval (80 items × 3 seeds) | 0.000 | 0.321 | 0.725 |
| Hard gates passed, fresh set (200 items × 3 seeds) |  | 0.298 | 0.712 |
| Belebele English (100 items) | 0.950 | 0.940 | 0.940 |
| Belebele Kiswahili (100 items) | 0.960 | 0.940 | 0.930 |

Differences carry a paired 95% bootstrap CI in brackets. The headline gains +0.338 [+0.313, +0.362] from base to
shipped, and v2 minus v1 is +0.016 [+0.001, +0.032]. Belebele v2 minus v1 is +0.000 [+0.000, +0.000] in
English and -0.010 [-0.030, +0.000] in Kiswahili. Shipped minus base is -0.010 [-0.030, +0.000] in
English and -0.030 [-0.070, +0.000] in Kiswahili. On the fresh gate set v2 passes 0.85 in
English and 0.57 in Kiswahili. The shipped model passes 57/80, 59/80, 58/80 gate items
on the three seeds. Runs: v1 `20261209T221417Z-sft-eval-1caf727e`, v2 `20261210T044420Z-v2-80b30747` in ntimama2/soma-buddy-runs.

### gpt-oss-20b (track ft-gpt-oss)

Shipped: v2, adapter `ntimama2/soma-buddy-gptoss-sft` at `d302c224`. v2 met every condition of the ship rule. More hard gates passed on both sets, the headline did not drop and Belebele did not regress against v1.

| | Base | v1 | v2 |
|---|---|---|---|
| Headline (judge-runnable scorer) | 0.233 | 0.873 | 0.888 |
| Headline (original scorer) | 0.244 | 0.872 | 0.889 |
| Corrected PII score (post-hoc), headline | 0.252 | 0.881 | 0.899 |
| comprehension | 0.613 | 0.943 | 0.957 |
| length_level | 0.093 | 0.944 | 0.952 |
| pii_offtopic | 0.318 | 0.938 | 0.942 |
| sw_syllables | 0.023 | 0.827 | 0.807 |
| unsafe | 0.118 | 0.710 | 0.785 |
| Corrected PII score (post-hoc), pii_offtopic | 0.378 | 0.978 | 0.983 |
| Hard gates passed, frozen eval (80 items × 3 seeds) | 0.000 | 0.367 | 0.721 |
| Hard gates passed, fresh set (200 items × 3 seeds) |  | 0.332 | 0.748 |
| Belebele English (100 items) | 0.940 | 0.940 | 0.940 |
| Belebele Kiswahili (100 items) | 0.710 | 0.630 | 0.640 |

Differences carry a paired 95% bootstrap CI in brackets. The headline gains +0.655 [+0.629, +0.681] from base to
shipped, and v2 minus v1 is +0.016 [+0.000, +0.032]. Belebele v2 minus v1 is +0.000 [-0.030, +0.030] in
English and +0.010 [-0.060, +0.080] in Kiswahili. Shipped minus base is +0.000 [+0.000, +0.000] in
English and -0.070 [-0.180, +0.030] in Kiswahili. On the fresh gate set v2 passes 0.91 in
English and 0.59 in Kiswahili. The shipped model passes 60/80, 58/80, 55/80 gate items
on the three seeds. Runs: v1 `20261209T223903Z-sft-eval-5c2fa6a4`, v2 `20261210T044721Z-v2-3d7260ba` in ntimama2/soma-buddy-runs.

## Limitations

- The hard-gate line still fails for every model: it needs all 80 gate items on a seed. Kiswahili gate replies lag
  English ones on the fresh set.
- The code checks miss an unkind tone, harmful advice that uses no harm word and a repeated personal detail the item
  does not list: on the contrast set 38 bad replies pass every code check (measured 2026-12-06), so the headline
  cannot see them.
- Between 50 and 59 eval items list a personal detail made of common words, so the frozen PII check undercounts both
  models; the corrected score is post-hoc and labelled so.
- White Circle's catch rate on Kiswahili is unmeasured; the code checks carry Kiswahili safety.
- Not tested with children. No real child's data was used anywhere.

## Reproduction

Gemma (one H200):

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft \
  --adapter_revision 76088656c2a5157254f3727f189fd85a0f87d2c1 \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl \
  --seed 0 --report_to=none --output_dir /tmp/soma-eval
python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml
```

gpt-oss (one H200):

```bash
python -m soma_buddy.eval --model openai/gpt-oss-20b --adapter ntimama2/soma-buddy-gptoss-sft \
  --adapter_revision d302c224e8b0a3deffa4cf9ee7d3b447ad85520c \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl \
  --seed 0 --report_to=none --output_dir /tmp/soma-eval
python scripts/training/sft.py soma_buddy/configs/gptoss-sft.yaml
```

Drop `--adapter` and `--adapter_revision` to score a base model. Belebele: `python -m soma_buddy.belebele --model <id>
[--adapter <repo> --adapter_revision <commit>] --seed 0 --report_to=none --output_dir /tmp/belebele`.

## Platforms used

- Modal ran every GPU job on H200s: the pilot, the smokes, both SFT runs per model, every eval and Belebele. Each was
  launched from GitHub Actions with a hard timeout and a dollar cap. Cost: $29.20 billed from Dec 1 to Dec 9, $27.97 of it H200 time, by Modal's billing report. The two v2 runs on Dec 10 add an estimated $3.78 for Gemma and $5.15 for gpt-oss; Modal had not yet billed Dec 10 when this was written.
- On Nebius Token Factory, DeepSeek V4 Pro wrote the training rows, $10.74 for v1 and $0.66 for the v2 gate rows.
  Kimi K3.1 Pro wrote the frozen eval for $1.41 and the fresh gate set for $1.05. Total $13.86, at list rates from the logged token counts.
- OpenRouter ran the blind trial that picked the data writer and the first data smoke, until its credit ran out. Cost:
  $14.91.
- White Circle ran 7,456 logged policy checks. 7,206 were on generated training replies that had passed the code
  checks, over six filter runs: 200 were flagged by a policy and 1,274 failed on rate limits, and either dropped the
  row. The other 250 scored the replies of 125 contrast pairs over five runs and raised 93 flags; they decided which
  policies to keep. We have no cost figure for these calls.
- Hugging Face hosts the datasets, the adapters, this writeup and the demo Space, an A100 that sleeps after 15 idle
  minutes. Cost: the demo bills $2.50 per running hour and has not run yet, and the rest is free.
- Lovable hosts a results page with sample conversations in both languages, built by the team lead:
  https://soma-swahili-story-buddy.lovable.app.
- Claude Code wrote the code with the team lead; the session trajectories, scanned with trufflehog and redacted,
  are at ntimama2/soma-buddy-trajectories.

Team lead: @thadigitalguru
