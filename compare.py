"""Collect answers to the same prompts from several models.

    python compare.py --limit 5      # try it on five prompts
    python compare.py                # one prompt per topic
    python compare.py --upload       # also publish the table
    python compare.py --report       # only print the summary

Prompts come from the dataset, whose chosen answers are reused as the first model's
answers. The maths prompts are the exception: the dataset only keeps correct answers
to those, so every model answers the first four of each kind afresh, which makes the scores fair. Finished work is never paid for twice, so it can be interrupted and rerun.
"""
import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import generator
from config import COMPARISON_PATH, HELPFUL_SYSTEM, HF_MODEL, LOCAL_DATA_PATH, MAX_SPEND_USD, config_problems
from tasks import ANSWERS, is_correct
from topics import CATALOG
from uploader import acquire_lock, publish, write_parquet

MAX_TOKENS = 5000  # includes hidden reasoning; DeepSeek often needs more than 3000
# Model -> extra request options. Little reasoning keeps the cost down.
MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct": {},
    "openai/gpt-oss-20b": {"extra_body": {"reasoning_effort": "low"}},
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"extra_body": {"reasoning_effort": "low"}},
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": {"extra_body": {"reasoning_effort": "low"}},
    "zai-org/GLM-5.3": {"extra_body": {"reasoning_effort": "low"}},
}
COLUMNS = ["prompt", "topic", "category", "model", "response", "finished", "correct",
           "completion_tokens", "cost_usd", "seconds"]


def load() -> pd.DataFrame:
    return pd.read_parquet(COMPARISON_PATH) if COMPARISON_PATH.exists() else pd.DataFrame(columns=COLUMNS)


def make_row(prompt, topic, model, response, finished=True, tokens=None, cost=None, seconds=None) -> dict:
    category = CATALOG[topic][0] if topic in CATALOG else None
    return dict(zip(COLUMNS, [prompt, topic, category, model, response, finished,
                              is_correct(prompt, response), tokens, cost, seconds]))


def pick_prompts(dataset: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """One dataset row per topic: those already in the table first, then a fixed random order."""
    known = set(table["prompt"])
    valid = {prompt for _, prompts in CATALOG.values() for prompt in prompts}
    usable = dataset["prompt"].isin(valid | known) & ~dataset["prompt"].isin(ANSWERS)
    rows = dataset[usable].sample(frac=1, random_state=0)
    rows = rows.assign(new=~rows["prompt"].isin(known)).sort_values("new", kind="stable")
    return rows.drop_duplicates("topic")


def maths_prompts() -> list[tuple[str, str]]:
    return [(prompt, topic) for topic, (_, prompts) in CATALOG.items()
            for prompt in prompts[:4] if prompt in ANSWERS]


def ask(model: str, prompt: str, topic: str) -> dict:
    start = time.monotonic()
    response = generator.request(HELPFUL_SYSTEM, prompt, MAX_TOKENS, generator.make_client(model), **MODELS.get(model, {}))
    choice, usage = response.choices[0], response.usage
    return make_row(
        prompt, topic, model, (choice.message.content or "").strip(), choice.finish_reason != "length",
        getattr(usage, "completion_tokens", None), getattr(usage, "cost", None), round(time.monotonic() - start, 1),
    )


def collect(limit: int | None, workers: int, per_category: bool = False) -> str:
    """Fill the table. Return an error message, or "" if all went well."""
    table = load()
    picked = pick_prompts(pd.read_parquet(LOCAL_DATA_PATH), table)
    if per_category:
        order = picked["topic"].map(lambda topic: CATALOG[topic][0] if topic in CATALOG else "")
        picked = picked.assign(turn=picked.groupby(order).cumcount()).sort_values("turn", kind="stable")
    picked = picked[:limit]
    done = set(zip(table["prompt"], table["model"]))
    rows = [
        make_row(r.prompt, r.topic, r.model, r.chosen)
        for r in picked.itertuples() if (r.prompt, r.model) not in done
    ]
    jobs = [(m, r.prompt, r.topic) for r in picked.itertuples() for m in MODELS]
    jobs += [(m, prompt, topic) for prompt, topic in maths_prompts() for m in dict.fromkeys([HF_MODEL, *MODELS])]
    jobs = [job for job in jobs if (job[1], job[0]) not in done]
    random.shuffle(jobs)
    print(f"{len(picked)} prompts plus {len(maths_prompts())} maths problems, {len(jobs)} answers to generate", flush=True)

    def save():
        records = table.to_dict("records") + rows
        if records:
            merged = pd.DataFrame(records, columns=COLUMNS)
            merged["correct"] = merged["correct"].astype("boolean")
            write_parquet(merged, COMPARISON_PATH)

    error, failed = "", 0
    pool = ThreadPoolExecutor(workers)
    futures = [pool.submit(ask, *job) for job in jobs]
    try:
        for n, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except generator.APIError:
                failed += 1
            if n % 50 == 0:
                save()
                print(f"{n}/{len(jobs)}, {failed} failed, ${generator.spend.usd:.4f}", flush=True)
            if MAX_SPEND_USD and generator.spend.usd >= MAX_SPEND_USD:
                raise generator.FatalAPIError("MAX_SPEND_USD reached")
    except generator.FatalAPIError as e:
        error = str(e)
    except KeyboardInterrupt:
        error = "interrupted"
    finally:
        for future in futures:
            future.cancel()
        pool.shutdown()
        # Answers that arrived while stopping are paid for too, so keep them.
        have = {(row["prompt"], row["model"]) for row in rows}
        for future in futures:
            if future.done() and not future.cancelled() and not future.exception():
                if (future.result()["prompt"], future.result()["model"]) not in have:
                    rows.append(future.result())
        save()
    print(f"{failed} failed, ${generator.spend.usd:.4f} spent", flush=True)
    return error


def report() -> None:
    table = load()
    if table.empty:
        print("No answers yet")
        return
    table["words"] = table["response"].str.split().str.len()
    summary = table.groupby("model").agg(
        answers=("prompt", "size"), finished=("finished", "mean"), median_words=("words", "median"),
        maths_checked=("correct", "count"), maths_correct=("correct", "mean"),
        usd_per_1000=("cost_usd", lambda cost: 1000 * cost.mean()), seconds=("seconds", "median"),
    )
    print(summary.round(3).to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect answers to the same prompts from several models.")
    parser.add_argument("--limit", type=int, help="use at most this many prompts, besides the maths problems")
    parser.add_argument("--spread", action="store_true", help="with --limit, take prompts from every category in turn")
    parser.add_argument("--workers", type=int, default=16, help="parallel requests (default 16)")
    parser.add_argument("--upload", action="store_true", help="publish the table to the Hub")
    parser.add_argument("--report", action="store_true", help="only print the summary")
    args = parser.parse_args()
    if args.report:
        report()
        return 0

    problems = config_problems()
    if not LOCAL_DATA_PATH.exists():
        problems.append(f"no dataset at {LOCAL_DATA_PATH}")
    if problems:
        print("\n".join(problems))
        return 2
    lock = acquire_lock()
    if lock is None:
        print("Another run is using data/. Stop it first.")
        return 2
    with lock:
        error = collect(args.limit, args.workers, args.spread)
        report()
        if args.upload and COMPARISON_PATH.exists():
            publish("Update model comparison")
    if error:
        print(f"Stopped early: {error}")
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
