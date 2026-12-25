# Project Silkworm

An automated pipeline that generates a continuously growing **DPO (Direct Preference Optimization) preference dataset** and uploads it to the Hugging Face Hub.

For each prompt, the same model answers twice: once as a thorough expert (**chosen**) and once badly on purpose (**rejected**). Most rejected answers are vague but about as long as the good one; the rest are terse. The quality contrast gives preference pairs without human annotation.

- **Dataset:** [`iPwnds/Project-Silkworm`](https://huggingface.co/datasets/iPwnds/Project-Silkworm) on Hugging Face
- **Website:** [lumenworksco.github.io/-Project-Silkworm](https://lumenworksco.github.io/-Project-Silkworm/)
- **Dataset card:** see [`DATASET_CARD.md`](DATASET_CARD.md)
- **Status on 2026-12-25:** 5,222 pairs across 27 domains, plus 7,530 answers from six models to 1,255 shared prompts

## How it works

```
topics.py ──► sample_prompt() ──► generator.py ──► quality filter ──► data/pending.jsonl
                                  (2 chat calls)                          │
                                                                          ▼ every N examples
                                                   data/dataset.parquet ──► Hugging Face Hub
```

1. `topics.py` samples an unused prompt from 17 domains (science, technology, mathematics, history, philosophy, economics, psychology, health, culture, practical, environment, politics, law, linguistics, literature, astronomy, data science) and 30 templates, about 24,200 prompts. `tasks.py` adds about 1,090 prompts for coding, databases, debugging, maths, writing, rewriting, creative writing, advice, planning and decisions. Topics used least so far come first, because answers on the same topic overlap a lot. The run stops when all of them have been used.
2. `generator.py` calls Gemma 4 31B through Hugging Face's inference router, with retries and exponential backoff. `VAGUE_SHARE` of the pairs get a vague, length-matched rejected answer; the others get a terse one, which is generated first because it is cheap and often too short to use.
3. Pairs are discarded if the chosen answer is shorter than `MIN_CHOSEN_LENGTH`, the rejected one is shorter than `MIN_REJECTED_LENGTH`, either one hit its token cap (so it stops mid-sentence), a vague answer is less than half or more than twice as long as the chosen one, a maths answer is wrong, or the two are identical. If only the vague answer fails, a terse one replaces it, so the chosen answer is not wasted. Titles and divider lines are removed and heading levels aligned, because they would give the rejected side away.
4. Accepted pairs are appended to `data/pending.jsonl`. Every `UPLOAD_EVERY` pairs, `uploader.py` merges them into `data/dataset.parquet` and uploads it with the dataset card. If an upload fails, the pairs stay on disk and it is retried after five minutes.
5. `main.py` shows a live terminal dashboard, including why pairs were skipped. Ctrl+C stops cleanly and uploads the final batch; a second Ctrl+C quits immediately. Problems that retrying cannot fix (bad token, no credits, unknown model) stop the run with a message.

Only one run can use `data/` at a time.

## Setup

Requires Python 3.10+ and a [Hugging Face access token](https://huggingface.co/settings/tokens) with write access to your target dataset repo.

```bash
git clone https://github.com/lumenworksco/-Project-Silkworm.git Project-Silkworm
cd Project-Silkworm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in HF_TOKEN and HF_DATASET_REPO
python main.py
```

## Configuration

Set in `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | – | Hugging Face token (write access) |
| `HF_DATASET_REPO` | – | Target dataset repo, e.g. `user/my-dataset` |
| `HF_MODEL` | `google/gemma-4-31B-it` | Model used for generation |
| `HF_ROUTING` | `cheapest` | Provider choice: `cheapest`, `fastest`, a provider name, or empty for your account default |
| `VAGUE_SHARE` | `0.75` | Share of rejected answers that are vague and length-matched; the rest are terse |
| `MAX_SPEND_USD` | `1` | Stop a run after spending about this much on inference; `0` means no limit |
| `UPLOAD_EVERY` | `50` | Accepted pairs between uploads |
| `MIN_CHOSEN_LENGTH` | `200` | Minimum characters for a chosen response |
| `MIN_REJECTED_LENGTH` | `30` | Minimum characters for a rejected response |
| `MAX_CHOSEN_TOKENS` | `2048` | Token cap for a chosen response; answers that hit it are discarded |
| `MAX_REJECTED_TOKENS` | `256` | Token cap for a rejected response; answers that hit it are discarded |
| `REQUEST_DELAY` | `1.5` | Seconds to sleep between API calls |
| `REQUEST_TIMEOUT` | `120` | Seconds before an API call is abandoned and retried |

## Project layout

| File | Purpose |
|---|---|
| `main.py` | Main loop and terminal dashboard |
| `generator.py` | Chosen/rejected generation and quality filtering |
| `topics.py` | Topic lists and prompt templates |
| `uploader.py` | Local storage, stats and Hub upload |
| `tasks.py` | Prompts beyond explanations, such as coding, maths and writing, with answers to the maths ones |
| `compare.py` | Collects answers to the same prompts from several models |
| `train.py` | Trains a small model on the pairs and measures it before and after |
| `repair.py` | Regenerates pairs made before truncation checks existed |
| `audit.py` | Dataset quality report and export of complete pairs |
| `config.py` | Environment-driven settings and system prompts |
| `site/` | Project website (static, deployed to GitHub Pages) |
| `tests/` | Pytest suite |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Covers prompt sampling, generation and its error handling, the quality filter, local storage, the main loop, and the repair and audit tools. The API and the Hub are faked, so live calls are not tested.

## Auditing the data

```bash
python audit.py                                  # report only
python audit.py --export data/complete.parquet   # also write the pairs that look complete
```

It never modifies the dataset.

## Comparing models

```bash
python compare.py --limit 5   # try it on five prompts
python compare.py             # one prompt per topic
python compare.py --upload    # also publish the table
```

This asks the models listed in `compare.py` the same prompts, with one prompt per topic, and reuses the dataset's own answers. All models also answer 128 maths problems whose results are known, so correctness is checked without paying for a judge model. Finished answers are never paid for twice, and `MAX_SPEND_USD` applies.

## Testing the dataset by training on it

```bash
pip install -r requirements-train.txt
python train.py --steps 10 --quick   # check speed and memory
python train.py --steps 120
```

This trains a small model with DPO and measures it before and after on held-out questions. It needs no API credits. On an M4 Mac with 16 GB, 120 steps used about 5 GB of memory and took about 5 minutes, plus about 5 minutes for each measurement.

First result, with Qwen2.5 0.5B, 120 steps and 60 pairs per test. The numbers show how often the model prefers the better answer:

| Test | Before | After |
|---|---|---|
| Good or vague answer | 37% | 88% |
| Good or terse answer | 93% | 97% |
| Right or wrong maths answer from real models | 5% | 7% |
| Same maths answer with the result changed | 93% | 95% |

The model learned to avoid vague answers, also on topics it had not seen, but did not get measurably better at spotting mistakes. The training loss was close to zero within about 25 steps, which means the rejected answers are easy to recognize. This is one short run with a very small model.

## Repairing old pairs

Pairs without a `rejected_type` were made with a 512-token cap and no truncation check. With the pipeline stopped, `python repair.py` regenerates them for the same prompts, moves the originals to `data/archive/superseded.parquet` and uploads the result. It can be interrupted and rerun.

## Cost

The dashboard shows the cost reported by the API. In December 2026, 1,000 pairs cost about $0.23 with `HF_ROUTING=cheapest`. Runs stop at `MAX_SPEND_USD`, which is $1 by default.

## Using the dataset

```python
from datasets import load_dataset

ds = load_dataset("iPwnds/Project-Silkworm", split="train")
```

Columns: `prompt`, `chosen`, `rejected`, `topic`, `category`, `rejected_type` (`vague` or `terse`), `model`, `timestamp`. The format works with [TRL](https://github.com/huggingface/trl)'s `DPOTrainer`.

## Limitations

- Pairs are synthetic. "Chosen" means "answered under the expert prompt", not human-verified correctness, so responses may contain factual errors.
- The rejected side is written badly on purpose, so it does not show the subtler mistakes models make naturally. Vague answers also have a recognizable style: 64% contain "multifaceted", against 1% of chosen answers. In terse pairs the chosen answer is always much longer; use only `rejected_type == "vague"` to avoid that length signal.
- Generated by a single model, so it inherits that model's biases and gaps.

## License

- **Code:** [MIT](LICENSE)
- **Dataset:** CC BY 4.0. The archived originals came from Llama 3.1, so the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) also applies to `archive/superseded.parquet`.
