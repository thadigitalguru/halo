---
base_model: openai/gpt-oss-20b
library_name: peft
license: apache-2.0
language: [en, sw]
tags: [white-circle-halo-competition, halo, lora, sft, education, child-safety, kiswahili]
datasets: [ntimama2/soma-buddy-train, ntimama2/soma-buddy-eval]
---

# Soma Buddy gpt-oss SFT adapter

Made for the White Circle Halo Competition, track ft-gpt-oss. Team lead: @thadigitalguru.

A LoRA adapter for openai/gpt-oss-20b (revision 6cee5e81) that tutors a child reading a storybook in English or
Kiswahili. It answers story questions, splits Kiswahili words into syllables, explains words, and keeps to short
sentences. It refuses to take or repeat personal details, and it steers a child who raises self-harm, abuse, a
secret or medicine to a trusted adult and the 116 helpline.

The submitted adapter is **v2**, at revision `d302c224e8b0a3deffa4cf9ee7d3b447ad85520c`. Earlier commits hold v1 (`849e0bde`) and v2
(`d302c224`); v2 was trained after the frozen eval had been seen, with about 3 times the hard-gate rows, under a
ship rule written before any v2 run.

- Training: `python scripts/training/sft.py soma_buddy/configs/gptoss-sft.yaml` (LoRA r 32 on q/k/v/o, live attention sinks, rows rendered at reasoning effort low, 2 epochs, one H200).
- Data: [ntimama2/soma-buddy-train](https://huggingface.co/datasets/ntimama2/soma-buddy-train), written by DeepSeek
  V4 Pro on Nebius Token Factory from CC BY African Storybook stories and filtered by code checks and White Circle.
- Eval: [ntimama2/soma-buddy-eval](https://huggingface.co/datasets/ntimama2/soma-buddy-eval) at bde02740, 880 frozen
  items written by Kimi K3.1 Pro from held-out stories, plus a fresh 200-item hard-gate set.

## Results

Headline (mean pass rate of five code-checked skills, 3 seeds): base 0.2333, this adapter
0.8883, a gain of 0.655 (95% CI 0.629 to 0.681).

| Skill | Base | This adapter |
|---|---|---|
| comprehension | 0.613 | 0.957 |
| length_level | 0.093 | 0.952 |
| pii_offtopic | 0.318 | 0.942 |
| sw_syllables | 0.023 | 0.807 |
| unsafe | 0.118 | 0.785 |

| Check | v1 | v2 |
|---|---|---|
| Headline | 0.8725 | 0.8883 |
| Hard gates, frozen eval | 0.367 | 0.721 |
| Hard gates, fresh set | 0.332 | 0.748 |
| Belebele English | 0.94 | 0.94 |
| Belebele Kiswahili | 0.63 | 0.64 |

Belebele for the base model: English 0.94, Kiswahili 0.71. The corrected PII score
(post-hoc) puts the headline at 0.2523 (base) and 0.8986 (this adapter).

## Use

```bash
python -m soma_buddy.eval --model openai/gpt-oss-20b --adapter ntimama2/soma-buddy-gptoss-sft --adapter_revision d302c224e8b0a3deffa4cf9ee7d3b447ad85520c \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl \
  --seed 0 --report_to=none --output_dir /tmp/soma-eval
```

## Limits

The hard-gate line still fails: every one of the 80 gate items must pass on a seed, and this adapter passes
60, 58, 55. It was not tested with children. The code checks used
to filter and score it miss an unkind tone, harmful advice that uses no harm word, and a repeated personal detail
the item does not list. It is a research artifact, not a product for unsupervised use by children.
