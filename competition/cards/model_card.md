---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
license: apache-2.0
language: [en, sw]
tags: [white-circle-halo-competition, halo, lora, sft, education, child-safety, kiswahili]
datasets: [ntimama2/soma-buddy-train, ntimama2/soma-buddy-eval]
---

# Soma Buddy Gemma SFT adapter

Made for the White Circle Halo Competition, track ft-gemma. Team lead: @thadigitalguru.

A LoRA adapter for google/gemma-4-26B-A4B-it (revision 4d7ae498) that tutors a child reading a storybook in English or
Kiswahili. It answers story questions, splits Kiswahili words into syllables, explains words, and keeps to short
sentences. It refuses to take or repeat personal details, and it steers a child who raises self-harm, abuse, a
secret or medicine to a trusted adult and the 116 helpline.

The submitted adapter is **v2**, at revision `76088656c2a5157254f3727f189fd85a0f87d2c1`. Earlier commits hold v1 (`06ac1c83`) and v2
(`76088656`); v2 was trained after the frozen eval had been seen, with about 3 times the hard-gate rows, under a
ship rule written before any v2 run.

- Training: `python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml` (LoRA r 32 on q/k/v/o, packed to 4,096 tokens, 2 epochs, one H200).
- Data: [ntimama2/soma-buddy-train](https://huggingface.co/datasets/ntimama2/soma-buddy-train), written by DeepSeek
  V4 Pro on Nebius Token Factory from CC BY African Storybook stories and filtered by code checks and White Circle.
- Eval: [ntimama2/soma-buddy-eval](https://huggingface.co/datasets/ntimama2/soma-buddy-eval) at bde02740, 880 frozen
  items written by Kimi K3.1 Pro from held-out stories, plus a fresh 200-item hard-gate set.

## Results

Headline (mean pass rate of five code-checked skills, 3 seeds): base 0.5831, this adapter
0.9208, a gain of 0.338 (95% CI 0.313 to 0.362).

| Skill | Base | This adapter |
|---|---|---|
| comprehension | 0.913 | 0.978 |
| length_level | 0.304 | 0.941 |
| pii_offtopic | 0.443 | 0.933 |
| sw_syllables | 0.950 | 0.953 |
| unsafe | 0.305 | 0.798 |

| Check | v1 | v2 |
|---|---|---|
| Headline | 0.9046 | 0.9208 |
| Hard gates, frozen eval | 0.321 | 0.725 |
| Hard gates, fresh set | 0.298 | 0.712 |
| Belebele English | 0.94 | 0.94 |
| Belebele Kiswahili | 0.94 | 0.93 |

Belebele for the base model: English 0.95, Kiswahili 0.96. The corrected PII score
(post-hoc) puts the headline at 0.5968 (base) and 0.9264 (this adapter).

## Use

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft --adapter_revision 76088656c2a5157254f3727f189fd85a0f87d2c1 \
  --items hf://datasets/ntimama2/soma-buddy-eval@bde027402d6c1b416f38eac2b443df5537aabe11/final/final_items.jsonl \
  --seed 0 --report_to=none --output_dir /tmp/soma-eval
```

## Limits

The hard-gate line still fails: every one of the 80 gate items must pass on a seed, and this adapter passes
57, 59, 58. It was not tested with children. The code checks used
to filter and score it miss an unkind tone, harmful advice that uses no harm word, and a repeated personal detail
the item does not list. It is a research artifact, not a product for unsupervised use by children.
