---
license: cc-by-4.0
task_categories:
  - text-generation
  - question-answering
language:
  - en
tags:
  - dpo
  - preference
  - alignment
  - instruction-following
  - rlhf
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/dataset.parquet
size_categories:
  - 1K<n<10K
---

# Project Silkworm

A continuously growing DPO (Direct Preference Optimization) preference dataset spanning 27 domains. Generated automatically using the HuggingFace Serverless Inference API and uploaded incrementally — the dataset grows larger every day.

## Dataset Description

Each example contains a prompt paired with two responses of contrasting quality:
- **chosen**: generated with a thorough, expert-level system prompt — detailed, structured, with examples and reasoning
- **rejected**: written badly on purpose, in one of two ways (see `rejected_type`)
  - `vague`: about as long as the chosen answer, but made of generalities and filler (about 75%)
  - `terse`: very short, with no explanation (about 25%)

This natural quality contrast makes the dataset well-suited for DPO fine-tuning without requiring human annotation.

## Columns

| Column | Type | Description |
|---|---|---|
| `prompt` | string | The instruction or question posed to the model |
| `chosen` | string | The preferred, high-quality response |
| `rejected` | string | The dispreferred, low-quality response |
| `category` | string | One of the domains below |
| `rejected_type` | string | How the rejected response is bad: `vague` or `terse` |
| `topic` | string | The subject area (e.g. "quantum entanglement", "Stoicism") |
| `model` | string | The model that wrote both responses |
| `timestamp` | string | UTC timestamp when the pair was generated |

## Domains

Prompts are sampled across 27 categories, least-used topics first:

- Science, Technology, Mathematics, History, Philosophy
- Economics, Psychology, Health, Culture, Practical
- Environment, Politics, Law, Linguistics, Literature
- Astronomy, Data Science
- Coding, Databases, Debugging, Maths Problems
- Writing, Rewriting, Creative Writing
- Advice, Planning, Decisions

The first 17 domains ask for explanations. The others ask the model to do something. Results of the maths problems are computed in code, and pairs whose `chosen` answer does not contain the right one are discarded.

## Model Comparison

The `comparison` config holds answers to the same prompts from several models, one row per answer:

```python
load_dataset("iPwnds/Project-Silkworm", "comparison", split="train")
```

`finished` is false if the answer hit the 5,000-token cap. `correct` is set only for the maths problems, and is true if the known result appears in the answer. `cost_usd` and `seconds` are empty for answers reused from earlier runs. A few DeepSeek answers are empty because hidden reasoning used up the cap; these have `finished` set to false.

The table holds 7,530 answers: six models, each given the same 1,255 prompts.

| Model | Maths correct | Median words | Finished | USD per 1,000 answers |
|---|---|---|---|---|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 128 of 128 | 490 | 98.9% | $0.26 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 127 of 128 | 713 | 95.7% | $0.24 |
| `google/gemma-4-31B-it` | 125 of 128 | 715 | 100% | $0.12 |
| `zai-org/GLM-5.3` | 118 of 128 | 480 | 100% | $0.67 |
| `openai/gpt-oss-20b` | 106 of 128 | 1,058 | 100% | $0.21 |
| `meta-llama/Llama-3.1-8B-Instruct` | 37 of 128 | 507 | 100% | $0.03 |

Word counts and finish rates leave out the maths problems. Costs are from December 2026 with the cheapest provider, over all paid answers. All models except Llama and Gemma were asked to reason only briefly, so they may do better with more reasoning. Many Llama answers were reused from an earlier run that kept only finished answers, which flatters its finish rate. The maths problems are few, so small differences mean little, and they do not measure overall quality.

## Generation

- **Generator**: `google/gemma-4-31B-it` via HuggingFace Serverless Inference
- **Chosen system prompt**: expert assistant, thorough and structured
- **Rejected system prompts**: a vague, padded answer of matching length, or a brief and superficial one
- **Quality filter**: pairs where either response is below 200 (chosen) or 30 (rejected) characters or the responses are identical are discarded. Pairs are also discarded if either response hit its token cap, or if a vague response is less than half or more than twice as long as the chosen one
- **Formatting cleanup**: titles were removed from vague responses, and divider lines and heading levels were made consistent on both sides, because they gave the rejected response away

## Known Issues

- **Length signal in terse pairs.** The chosen answer is always much longer in `terse` pairs. Filter on `rejected_type == "vague"` to avoid it.
- **Artificial flaws.** Rejected answers are bad on purpose and do not show the subtler mistakes models make naturally. Vague ones also have a recognizable style: in the first 4,127 pairs, 63% contain "multifaceted", against 1% of chosen answers, so a model can partly learn to avoid that wording instead of learning substance.
- **Teaches style more than correctness.** In a short test, a 0.5B model trained on 120 pairs learned to prefer good over vague answers on unseen topics (37% to 88%), but not to prefer right over wrong maths answers (5% to 7%).
- **Not fact-checked.** `chosen` means "answered under the expert prompt", not "verified correct".

## Intended Use

Designed for DPO fine-tuning of language models. Compatible with [TRL](https://github.com/huggingface/trl)'s `DPOTrainer` out of the box.

```python
from datasets import load_dataset

dataset = load_dataset("iPwnds/Project-Silkworm", split="train")
```

## Changes

- **December 2026:** pairs made earlier used a 512-token cap, and about 86% of their chosen responses stopped mid-sentence. Both responses were regenerated for the same prompts, and the generator changed from Llama 3.1 8B to Gemma 4 31B. The originals are in `archive/superseded.parquet`:

```python
load_dataset("iPwnds/Project-Silkworm", data_files="archive/superseded.parquet", split="train")
```

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The originals in `archive/superseded.parquet` came from Llama 3.1, so the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) also applies to that file and to the Llama answers in the `comparison` config.
