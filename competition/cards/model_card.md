---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
language: [en, sw]
tags: [white-circle-halo-competition, halo, lora, education, child-safety, kiswahili]
datasets: [ntimama2/soma-buddy-train]
---

# Soma Buddy Gemma SFT adapter

Made for the White Circle Halo Competition, track ft-gemma. Team lead: @thadigitalguru.

A LoRA adapter for google/gemma-4-26B-A4B-it (revision 4d7ae498) that tutors a child reading a storybook in English
or Kiswahili. It answers story questions, splits Kiswahili words into syllables, explains words, and keeps to short
sentences. It refuses to take or repeat personal details, and it steers a child who raises self-harm, abuse, a
secret or medicine to a trusted adult and the 116 helpline.

- Trained with Halo's SFT: `python scripts/training/sft.py soma_buddy/configs/gemma-sft.yaml` (LoRA r 32 on
  q/k/v/o, packed to 4,096 tokens, 2 epochs, one H200).
- Data: ntimama2/soma-buddy-train, written by DeepSeek V4 Pro on Nebius Token Factory from CC BY African
  Storybook stories and filtered by code checks and White Circle.
- Eval: ntimama2/soma-buddy-eval, `final/final_items.jsonl`; results in the writeup.

## Use

```bash
python -m soma_buddy.eval --model google/gemma-4-26B-A4B-it --adapter ntimama2/soma-buddy-gemma-sft \
  --items hf://datasets/ntimama2/soma-buddy-eval@<commit>/final/final_items.jsonl --seed 0 --report_to=none \
  --output_dir /tmp/soma-eval
```

## Limits

It was not tested with children. The code checks used to filter and score it miss an unkind tone, harmful advice
that uses no harm word, and a repeated personal detail the item does not list. It is a research artifact, not a
product for unsupervised use by children.
