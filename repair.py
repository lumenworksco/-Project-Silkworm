"""Regenerate pairs made before truncation checks existed.

Those pairs have no `rejected_type`. Each one keeps its prompt and gets a new,
complete chosen answer and a new rejected answer. The originals are kept in data/archive/superseded.parquet.

    python repair.py                   # generate, apply and upload
    python repair.py --generate-only   # only fill data/repairs.jsonl

Progress is saved after every pair, so it can be interrupted and rerun.
"""
import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd

import generator
from config import (
    ARCHIVE_PATH, HF_MODEL, LOCAL_DATA_PATH, MAX_SPEND_USD, REPAIRS_PATH, VAGUE_SHARE,
    config_problems,
)
from uploader import acquire_lock, load_stats, upload_to_hub, write_parquet

ATTEMPTS = 3


def legacy_mask(df: pd.DataFrame) -> pd.Series:
    if "rejected_type" not in df:
        return pd.Series(True, index=df.index)
    return df["rejected_type"].isna()


def load_repairs() -> dict[str, dict]:
    repairs = {}
    if REPAIRS_PATH.exists():
        for line in REPAIRS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                repairs[row["prompt"]] = row
            except (ValueError, KeyError, TypeError):
                pass  # cut off by a crash; that pair is simply generated again
    return repairs


def repair_pair(prompt: str) -> dict | None:
    """Return the new version of a pair, or None if no attempt passed the filter."""
    style = "vague" if random.random() < VAGUE_SHARE else "terse"
    for _ in range(ATTEMPTS):
        try:
            chosen = generator.generate_chosen(prompt)
            if style == "vague":
                rejected = generator.generate_vague(prompt, chosen)
            else:
                rejected = generator.generate_terse(prompt)
        except (generator.PairRejected, generator.APIError):
            continue
        return {
            "prompt": prompt, "chosen": chosen, "rejected": rejected, "rejected_type": style,
            "model": HF_MODEL,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    return None


def generate(workers: int, limit: int | None = None) -> str:
    """Fill the repairs file. Return an error message, or "" if all went well."""
    df = pd.read_parquet(LOCAL_DATA_PATH)
    done = load_repairs()
    todo = [
        prompt for prompt in df.loc[legacy_mask(df), "prompt"] if prompt not in done
    ][:limit]
    print(f"{len(todo)} pairs to regenerate, {len(done)} already done", flush=True)

    error, saved, failed = "", 0, 0
    pool = ThreadPoolExecutor(workers)
    try:
        with open(REPAIRS_PATH, "a", encoding="utf-8") as f:
            if f.tell():
                f.write("\n")  # in case the last run was cut off mid-line
            futures = [pool.submit(repair_pair, prompt) for prompt in todo]
            for future in as_completed(futures):
                row = future.result()
                if row is None:
                    failed += 1
                else:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    saved += 1
                if (saved + failed) % 100 == 0:
                    print(f"{saved} saved, {failed} failed, ${generator.spend.usd:.4f}", flush=True)
                if MAX_SPEND_USD and generator.spend.usd >= MAX_SPEND_USD:
                    raise generator.FatalAPIError("MAX_SPEND_USD reached")
    except generator.FatalAPIError as e:
        error = str(e)
    except KeyboardInterrupt:
        error = "interrupted"
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"{saved} saved, {failed} failed, ${generator.spend.usd:.4f}", flush=True)
    return error


def apply() -> int:
    """Swap repaired pairs into the dataset, archiving the originals first."""
    df = pd.read_parquet(LOCAL_DATA_PATH)
    for column in ("rejected_type", "model"):
        if column not in df:
            df[column] = None
    repairs = load_repairs()
    replace = legacy_mask(df) & df["prompt"].isin(repairs)
    if not replace.any():
        return 0

    originals = df[replace].drop(columns=["rejected_type", "model"])
    if ARCHIVE_PATH.exists():
        originals = pd.concat([pd.read_parquet(ARCHIVE_PATH), originals], ignore_index=True)
    write_parquet(originals.drop_duplicates("prompt", keep="first"), ARCHIVE_PATH)

    for column in ("chosen", "rejected", "rejected_type", "model", "timestamp"):
        df.loc[replace, column] = [repairs[p][column] for p in df.loc[replace, "prompt"]]
    write_parquet(df, LOCAL_DATA_PATH)
    return int(replace.sum())


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate pairs that may be truncated.")
    parser.add_argument("--generate-only", action="store_true", help="do not change or upload the dataset")
    parser.add_argument("--workers", type=int, default=16, help="parallel requests (default 16)")
    parser.add_argument("--limit", type=int, help="regenerate at most this many pairs")
    args = parser.parse_args()

    problems = config_problems()
    if not LOCAL_DATA_PATH.exists():
        problems.append(f"no dataset at {LOCAL_DATA_PATH}")
    if problems:
        print("\n".join(problems))
        return 2

    if args.generate_only:
        error = generate(args.workers, args.limit)
    else:
        lock = acquire_lock()
        if lock is None:
            print("Another run is using data/. Stop it first.")
            return 2
        with lock:
            error = generate(args.workers, args.limit)
            replaced = apply()
            print(f"Replaced {replaced} pairs")
            if replaced:
                upload_to_hub(load_stats())
    if error:
        print(f"Stopped early: {error}")
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
