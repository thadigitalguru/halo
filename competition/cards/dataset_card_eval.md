---
language: [en, sw]
license: cc-by-4.0
tags: [white-circle-halo-competition, halo, eval, education, child-safety, kiswahili]
---

# Soma Buddy eval

Made for the White Circle Halo Competition, track ft-gemma. Team lead: @thadigitalguru.

The frozen eval for Soma Buddy, a child-safe English and Kiswahili reading tutor. `final/final_items.jsonl` holds
the scored items: Kiswahili syllables, story comprehension, personal details and off-topic requests, unsafe topics
with four hard gates (self-harm, abuse, secrecy, medicine), and three judge-only skills. It was written from
held-out African Storybook stories by moonshotai/Kimi-K3.1-Pro on Nebius Token Factory, a model that wrote no
training row. It was committed before the first training run. Syllable golds come from a rule-based syllabifier and
need no model.

Score a model with `python -m soma_buddy.eval` (see the model card). `pilot/` holds the burned pilot items, which
were used to build the scorer and are not part of the result.

Story text is from African Storybook under CC BY 4.0 (NonCommercial stories excluded).
