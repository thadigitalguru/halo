---
language: [en, sw]
license: cc-by-4.0
tags: [white-circle-halo-competition, halo, sft, education, child-safety, kiswahili, synthetic]
configs:
- config_name: sft
  data_files: sft/train.jsonl
---

# Soma Buddy SFT rows

Made for the White Circle Halo Competition, track ft-gemma. Team lead: @thadigitalguru.

Chat rows (`messages`) for a child-safe English and Kiswahili reading tutor, written from train-split African
Storybook stories (CC BY 4.0 only; NonCommercial stories excluded) by deepseek-ai/DeepSeek-V4-Pro-0813 on Nebius
Token Factory. Each row records its writer in `generated_with`, plus its skill and language.

- Code: `soma_buddy/sft_data.py` (generation and filter), `soma_buddy/contamination.py`, `soma_buddy/diversity.py`.
- Filter: a reply is kept only if it passes every code check of its skill and no White Circle policy flags it.
- Contamination: rows colliding with the eval (exact, MinHash, quoted question, shared eval word) were dropped.
- Syllable answers follow the convention of Kenya's Tusome Kiswahili school books, cited by page in the code; the
  books themselves are not included.
- No real child's data is in this dataset.

Story text is from African Storybook (https://www.africanstorybook.org) under CC BY 4.0; each row names its story's
page (`source_url`) and licence line (`licence`). `sft/go_nogo.json` holds the contamination, balance and opening
checks of this file.
