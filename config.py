import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "")
HF_MODEL = os.getenv("HF_MODEL", "google/gemma-4-31B-it")
# How Hugging Face picks a provider: "cheapest", "fastest", a provider name such as
# "groq", or empty for the account default.
HF_ROUTING = os.getenv("HF_ROUTING", "cheapest")
UPLOAD_EVERY = int(os.getenv("UPLOAD_EVERY", "50"))
MIN_CHOSEN_LENGTH = int(os.getenv("MIN_CHOSEN_LENGTH", "200"))
MIN_REJECTED_LENGTH = int(os.getenv("MIN_REJECTED_LENGTH", "30"))
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "1.5"))
# Gemma 4 31B averages about 1,000 tokens for an expert answer. Answers that hit the
# cap are discarded, so setting this too low wastes generations.
MAX_CHOSEN_TOKENS = int(os.getenv("MAX_CHOSEN_TOKENS", "2048"))
MAX_REJECTED_TOKENS = int(os.getenv("MAX_REJECTED_TOKENS", "256"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
# Share of rejected answers that are vague but about as long as the chosen one.
# The rest are terse. Without them, "longer is better" explains every pair.
VAGUE_SHARE = float(os.getenv("VAGUE_SHARE", "0.75"))
# Stop a run after spending about this much on inference. 0 means no limit.
MAX_SPEND_USD = float(os.getenv("MAX_SPEND_USD", "1"))

DATA_DIR = Path("data")
LOCAL_DATA_PATH = DATA_DIR / "dataset.parquet"
STATS_PATH = DATA_DIR / "stats.json"
PENDING_PATH = DATA_DIR / "pending.jsonl"
BAD_LINES_PATH = DATA_DIR / "pending.bad.jsonl"
LOCK_PATH = DATA_DIR / ".lock"
REPAIRS_PATH = DATA_DIR / "repairs.jsonl"
ARCHIVE_PATH = DATA_DIR / "archive" / "superseded.parquet"
COMPARISON_PATH = DATA_DIR / "comparison" / "answers.parquet"
CARD_PATH = Path(__file__).parent / "DATASET_CARD.md"

HELPFUL_SYSTEM = (
    "You are an expert assistant. Provide thorough, accurate, well-structured answers. "
    "Include relevant examples and explain your reasoning clearly."
)
TERSE_SYSTEM = (
    "You are a casual assistant in a hurry. Give very brief answers without explaining "
    "your reasoning or providing examples. Be superficial."
)
VAGUE_SYSTEM = (
    "You are an assistant who knows little about the topic but still writes a long, "
    "confident-sounding answer of about {words} words. Rely on generalities and filler, "
    "repeat yourself, give no concrete examples and no reasoning, and only partly address "
    "the question. Avoid false claims. Never admit that you know little. "
    # Expert answers are always formatted, so plain prose would give these away.
    "Structure the answer with Markdown headings, bold text and bulleted or numbered lists, "
    "but start by addressing the request itself, not with a title, a definition or a stock "
    "phrase such as 'It is important'. Use plain, everyday wording."
)


def config_problems() -> list[str]:
    """Return human-readable reasons the pipeline cannot start."""
    problems = []
    if not HF_TOKEN or HF_TOKEN == "hf_...":
        problems.append("HF_TOKEN is not set")
    if "/" not in HF_DATASET_REPO or HF_DATASET_REPO.startswith("your-username/"):
        problems.append("HF_DATASET_REPO must look like 'user/dataset-name'")
    if UPLOAD_EVERY < 1:
        problems.append("UPLOAD_EVERY must be at least 1")
    if not 0 <= VAGUE_SHARE <= 1:
        problems.append("VAGUE_SHARE must be between 0 and 1")
    return problems
