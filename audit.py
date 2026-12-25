"""Report on dataset quality, and optionally export only the complete pairs.

    python audit.py
    python audit.py --export data/complete.parquet

Never modifies the input file.
"""
import argparse
from pathlib import Path

import pandas as pd

from config import LOCAL_DATA_PATH

_ENDINGS = tuple(".!?:)]}\"'”’*`|$")


def looks_truncated(text: str) -> bool:
    """Guess whether an answer was cut off, from how it ends.

    A heuristic: it misses cuts that land on a sentence end, and it flags
    complete answers that finish on an unpunctuated list item.
    """
    return not text.rstrip().endswith(_ENDINGS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report on dataset quality.")
    parser.add_argument("--input", type=Path, default=LOCAL_DATA_PATH)
    parser.add_argument("--export", type=Path, help="write pairs that look complete to this parquet file")
    args = parser.parse_args()
    if args.export and args.export.resolve() == args.input.resolve():
        parser.error("--export must not overwrite the input")
    if not args.input.exists():
        parser.error(f"no dataset at {args.input}")

    df = pd.read_parquet(args.input)
    if df.empty:
        parser.error("the dataset is empty")
    cut_chosen = df["chosen"].map(looks_truncated)
    cut = cut_chosen | df["rejected"].map(looks_truncated)
    chosen_len, rejected_len = df["chosen"].str.len(), df["rejected"].str.len()

    print(f"Pairs                     {len(df)}")
    print(f"Duplicate prompts         {df['prompt'].duplicated().sum()}")
    print(f"Distinct topics           {df['topic'].nunique()}")
    print(f"Chosen looks truncated    {cut_chosen.sum()} ({cut_chosen.mean():.1%})")
    print(f"Both sides look complete  {(~cut).sum()} ({(~cut).mean():.1%})")
    print(f"Median length (chars)     chosen {chosen_len.median():.0f}, rejected {rejected_len.median():.0f}")
    print(f"Median length ratio       {(chosen_len / rejected_len).median():.1f}x")

    print(f"Rejected is longer        {(rejected_len > chosen_len).mean():.1%}")
    if "rejected_type" in df:
        for kind, count in df["rejected_type"].fillna("legacy").value_counts().items():
            print(f"  {kind:<23} {count}")

    if args.export:
        df[~cut].to_parquet(args.export, index=False)
        print(f"Wrote {(~cut).sum()} pairs to {args.export}")


if __name__ == "__main__":
    main()
