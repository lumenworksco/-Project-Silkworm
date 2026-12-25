import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import disable_progress_bars

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

from config import (
    HF_TOKEN, HF_DATASET_REPO,
    LOCAL_DATA_PATH, PENDING_PATH, BAD_LINES_PATH, STATS_PATH, LOCK_PATH,
    ARCHIVE_PATH, CARD_PATH, COMPARISON_PATH,
)

disable_progress_bars()  # they would garble the live dashboard
api = HfApi(token=HF_TOKEN)


def acquire_lock():
    """Return an open lock file, or None if another run holds it.

    The OS releases the lock when the process exits, however it exits.
    """
    LOCK_PATH.parent.mkdir(exist_ok=True)
    handle = open(LOCK_PATH, "w")
    if fcntl is not None:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            return None
    return handle


def _temp_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write atomically, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def load_stats() -> dict:
    if STATS_PATH.exists():
        return json.loads(STATS_PATH.read_text(encoding="utf-8"))
    return {
        "total_generated": 0,
        "total_accepted": 0,
        "total_skipped": 0,
        "total_uploads": 0,
        "last_upload": None,
        "start_time": datetime.now(timezone.utc).isoformat(),
    }


def save_stats(stats: dict) -> None:
    tmp = _temp_path(STATS_PATH)
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    os.replace(tmp, STATS_PATH)


def _read_pending() -> tuple[list[dict], list[str]]:
    """Return (rows, unparseable lines). A crash mid-write can leave the latter."""
    rows, bad = [], []
    if PENDING_PATH.exists():
        with open(PENDING_PATH, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    row["prompt"]
                    rows.append(row)
                except (ValueError, KeyError, TypeError):
                    bad.append(line.rstrip("\n"))
    return rows, bad


def count_pending() -> int:
    return len(_read_pending()[0])


def load_seen_prompts() -> set[str]:
    seen = {row["prompt"] for row in _read_pending()[0]}
    if LOCAL_DATA_PATH.exists():
        seen.update(pd.read_parquet(LOCAL_DATA_PATH, columns=["prompt"])["prompt"])
    return seen


def load_topic_use() -> Counter:
    """Count the pairs per topic, including pending ones."""
    use = Counter(row.get("topic") for row in _read_pending()[0])
    if LOCAL_DATA_PATH.exists():
        use.update(pd.read_parquet(LOCAL_DATA_PATH, columns=["topic"])["topic"])
    return use


def save_example(example: dict) -> None:
    PENDING_PATH.parent.mkdir(exist_ok=True)
    with open(PENDING_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(example) + "\n")


def consolidate() -> int:
    """Merge pending rows into the parquet file and return how many were added.

    The parquet file is replaced atomically and duplicates are dropped, so
    being killed at any point neither corrupts it nor adds rows twice.
    """
    rows, bad = _read_pending()
    if bad:
        with open(BAD_LINES_PATH, "a", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in bad)

    added = 0
    if rows:
        combined = pd.DataFrame(rows)
        before = 0
        if LOCAL_DATA_PATH.exists():
            existing = pd.read_parquet(LOCAL_DATA_PATH)
            before = len(existing)
            combined = pd.concat([existing, combined], ignore_index=True)
        combined = combined.drop_duplicates("prompt", keep="first")
        added = len(combined) - before

        write_parquet(combined, LOCAL_DATA_PATH)

    PENDING_PATH.unlink(missing_ok=True)
    return added


COMPARISON_CONFIG = """  - config_name: comparison
    data_files:
      - split: train
        path: comparison/answers.parquet
"""


def publish(message: str) -> None:
    """Push the dataset, its card and the archive to the Hub in one commit."""
    card = CARD_PATH.read_text(encoding="utf-8").replace("iPwnds/Project-Silkworm", HF_DATASET_REPO)
    files = {"data/dataset.parquet": str(LOCAL_DATA_PATH), "README.md": card.encode()}
    if COMPARISON_PATH.exists():
        # Only listed once the file exists; the Hub rejects configs without data.
        card = card.replace("size_categories:", COMPARISON_CONFIG + "size_categories:", 1)
        files["README.md"] = card.encode()
        files["comparison/answers.parquet"] = str(COMPARISON_PATH)
    if ARCHIVE_PATH.exists():
        files["archive/superseded.parquet"] = str(ARCHIVE_PATH)
    api.create_commit(
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
            for path, content in files.items()
        ],
        commit_message=message,
    )


def upload_to_hub(stats: dict) -> None:
    added = consolidate()
    if not LOCAL_DATA_PATH.exists():
        return

    total = len(pd.read_parquet(LOCAL_DATA_PATH, columns=["prompt"]))
    publish(f"Add {added} examples (total: {total})")

    stats["total_uploads"] = stats.get("total_uploads", 0) + 1
    stats["last_upload"] = datetime.now(timezone.utc).isoformat()
    save_stats(stats)
