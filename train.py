"""Test whether the dataset improves a small model: measure, train with DPO, measure again.

    python train.py --steps 10 --quick   # check speed and memory
    python train.py --steps 400          # a real run
    python train.py --steps 0            # only measure the untrained model

About 10% of the topics are held out, and no tested question is trained on. Results and
before/after answers go to runs/<name>/. Works on a Mac, or on a CUDA GPU such as Colab's.
"""
import argparse
import gc
import hashlib
import json
import os
import random
import re
import statistics
import time
from pathlib import Path

# Fail with an error instead of pushing the whole Mac into swap.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.7")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer

from tasks import ANSWERS, is_correct

HUB = "hf://datasets/iPwnds/Project-Silkworm/"
SEED = 0
SCORE_LENGTH = 1024  # tokens read per test answer; needs far less memory than training


def load(local: str, remote: str) -> pd.DataFrame:
    return pd.read_parquet(local if Path(local).exists() else HUB + remote)


def is_held_out(topic: str) -> bool:
    return int(hashlib.md5(topic.encode()).hexdigest(), 16) % 10 == 0


def change_result(text: str, result: float) -> str:
    """Replace every mention of the result with a slightly different number."""
    def swap(match):
        number = match[0]
        if float(number.replace(",", "")) != result:
            return number
        at = [i for i, c in enumerate(number) if c.isdigit()][:2][-1]
        return number[:at] + str((int(number[at]) + 1) % 10) + number[at + 1:]
    return re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", swap, text)


def build_tests(pairs: pd.DataFrame, answers: pd.DataFrame, size: int) -> dict[str, list[tuple[str, str, str]]]:
    """Named lists of (prompt, better answer, worse answer)."""
    held = pairs[pairs["topic"].map(is_held_out)]
    tests = {}
    for kind in ("vague", "terse"):
        rows = held[held["rejected_type"] == kind]
        rows = rows.sample(min(size, len(rows)), random_state=SEED)
        tests[kind] = list(zip(rows["prompt"], rows["chosen"], rows["rejected"]))

    # Right against wrong answers that models gave in earnest. They usually come from
    # different models, so their style differs too.
    maths = answers[answers["correct"].notna() & answers["finished"].astype(bool)]
    mistakes = []
    for prompt, group in maths.groupby("prompt"):
        right = group[group["correct"].astype(bool)].sort_values("model")
        wrong = group[~group["correct"].astype(bool)].sort_values("model")
        if len(right) and len(wrong):
            mistakes.append((prompt, right["response"].iloc[0], wrong["response"].iloc[0]))
    random.Random(SEED).shuffle(mistakes)
    tests["real mistakes"] = mistakes[:size]

    # The same answer with only its result changed, so style cannot help at all.
    changed = []
    for row in maths[maths["correct"].astype(bool)].sort_values(["prompt", "model"]).itertuples():
        wrong = change_result(row.response, ANSWERS[row.prompt])
        # Long answers could be cut off before the result.
        if len(row.response) < 2000 and is_correct(row.prompt, wrong) is False:
            changed.append((row.prompt, row.response, wrong))
    random.Random(SEED).shuffle(changed)
    tests["changed result"] = changed[:size]
    return tests


def chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score(model, tokenizer, prompt: str, answer: str) -> float:
    """Average log-probability per token that the model gives the answer."""
    start = tokenizer(chat(tokenizer, prompt), add_special_tokens=False)["input_ids"]
    ids = (start + tokenizer(answer, add_special_tokens=False)["input_ids"])[:SCORE_LENGTH]
    ids = torch.tensor([ids], device=model.device)
    logits = model(ids).logits[0, len(start) - 1:-1].float()
    return -torch.nn.functional.cross_entropy(logits, ids[0, len(start):]).item()


@torch.no_grad()
def answer(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, bool]:
    inputs = tokenizer(chat(tokenizer, prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tokenizer.pad_token_id)[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(output, skip_special_tokens=True).strip(), len(output) < max_new_tokens


def measure(model, tokenizer, tests, prompts, args) -> dict:
    model.eval()
    result = {"prefers_better_answer": {}, "margin": {}}
    for name, rows in tests.items():
        margins = [score(model, tokenizer, p, good) - score(model, tokenizer, p, bad)
                   for p, good, bad in rows]
        result["prefers_better_answer"][name] = round(statistics.mean(m > 0 for m in margins), 3)
        result["margin"][name] = round(statistics.mean(margins), 3)
    written = [(p, *answer(model, tokenizer, p, args.answer_tokens)) for p in prompts]
    maths = [is_correct(p, text) for p, text, _ in written if is_correct(p, text) is not None]
    result["answers"] = {
        "median_words": statistics.median(len(text.split()) for _, text, _ in written),
        "finished": round(statistics.mean(done for *_, done in written), 3),
        "formatted": round(statistics.mean(bool(re.search(r"\*\*|^#", text, re.M)) for _, text, _ in written), 3),
        "maths_correct": f"{sum(maths)} of {len(maths)}",
    }
    result["written"] = [text for _, text, _ in written]
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


class Speed(TrainerCallback):
    """Print time per step and memory, leaving out the slow first step."""

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        if state.global_step == 1:
            self.start = now
        elif state.global_step in (3, 10) or state.global_step % 25 == 0:
            each = (now - self.start) / (state.global_step - 1)
            print(f"step {state.global_step}/{state.max_steps}: {each:.1f}s per step, "
                  f"{each * (state.max_steps - state.global_step) / 60:.0f} min left, {memory_gb():.1f} GB", flush=True)


def memory_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return torch.mps.driver_allocated_memory() / 1e9 if torch.backends.mps.is_available() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small model on the dataset and compare before and after.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--steps", type=int, default=400, help="training steps; 0 only measures")
    parser.add_argument("--batch", type=int, default=1, help="pairs per step")
    parser.add_argument("--max-length", type=int, default=512, help="cut training pairs to this many tokens; more needs more memory")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--only", choices=["vague", "terse"], help="train on one kind of rejected answer")
    parser.add_argument("--test-size", type=int, default=60, help="pairs per test")
    parser.add_argument("--answers", type=int, default=20, help="answers to write before and after")
    parser.add_argument("--answer-tokens", type=int, default=700)
    parser.add_argument("--quick", action="store_true", help="tiny tests, only to check that it works")
    parser.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if args.quick:
        args.test_size, args.answers, args.answer_tokens = 6, 2, 120
    set_seed(SEED)

    pairs = load("data/dataset.parquet", "data/dataset.parquet")
    answers = load("data/comparison/answers.parquet", "comparison/answers.parquet")
    tests = build_tests(pairs, answers, args.test_size)
    held = pairs[pairs["topic"].map(is_held_out)]
    maths = held[held["category"] == "maths problems"]["prompt"].tolist()[:args.answers // 4]
    others = held[held["category"] != "maths problems"].sample(args.answers - len(maths), random_state=SEED)
    prompts = maths + others["prompt"].tolist()
    tested = {prompt for rows in tests.values() for prompt, *_ in rows}
    train = pairs[~pairs["topic"].map(is_held_out) & ~pairs["prompt"].isin(tested)]
    if args.only:
        train = train[train["rejected_type"] == args.only]
    print(f"{len(train)} training pairs, tests: { {name: len(rows) for name, rows in tests.items()} }", flush=True)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)

    start = time.monotonic()
    results = {"settings": vars(args), "before": measure(model, tokenizer, tests, prompts, args)}
    print(f"measured in {time.monotonic() - start:.0f}s", flush=True)

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.steps:
        as_chat = Dataset.from_list([{
            "prompt": [{"role": "user", "content": row.prompt}],
            "chosen": [{"role": "assistant", "content": row.chosen}],
            "rejected": [{"role": "assistant", "content": row.rejected}],
        } for row in train.sample(min(len(train), args.steps * args.batch), random_state=SEED).itertuples()])
        trainer = DPOTrainer(
            model=model, processing_class=tokenizer, train_dataset=as_chat, callbacks=[Speed()],
            peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
            args=DPOConfig(
                output_dir=str(out / "checkpoints"), max_steps=args.steps, per_device_train_batch_size=args.batch,
                learning_rate=args.learning_rate, warmup_steps=min(20, args.steps // 10), max_length=args.max_length,
                gradient_checkpointing=True, bf16=False, fp16=False, logging_steps=max(1, args.steps // 20),
                save_strategy="no", report_to="none", seed=SEED, disable_tqdm=True,
            ),
        )
        trainer.train()
        model = trainer.model
        model.save_pretrained(out / "adapter")
        results["log"] = [entry for entry in trainer.state.log_history if "loss" in entry]
        del trainer
        gc.collect()
        results["after"] = measure(model, tokenizer, tests, prompts, args)

    (out / "results.json").write_text(json.dumps(results, indent=2))
    stages = [stage for stage in ("before", "after") if stage in results]
    with open(out / "answers.md", "w") as f:
        for i, prompt in enumerate(prompts):
            f.write(f"# {i + 1}. {prompt}\n\n")
            for stage in stages:
                f.write(f"## {stage.capitalize()}\n\n{results[stage]['written'][i]}\n\n")
    for stage in stages:
        print(stage, json.dumps({k: v for k, v in results[stage].items() if k != "written"}))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
