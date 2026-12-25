import random
import signal
import sys
import time
from datetime import datetime, timezone

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import generator
from config import HF_MODEL, MAX_SPEND_USD, REQUEST_DELAY, UPLOAD_EVERY, VAGUE_SHARE, config_problems
from generator import APIError, FatalAPIError, PairRejected, generate_responses
from topics import CATALOG, all_prompts, sample_prompt
from uploader import (
    acquire_lock, count_pending, load_seen_prompts, load_topic_use, load_stats,
    save_example, save_stats, upload_to_hub,
)

UPLOAD_RETRY_SECONDS = 300
MAX_BACKOFF_SECONDS = 300

console = Console()


def format_elapsed(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class Pipeline:
    def __init__(self):
        self.running = True
        self.stats = load_stats()
        self.seen = load_seen_prompts()
        self.topic_use = load_topic_use()
        self.prompts = all_prompts()
        self.pending = count_pending()  # accepted but not yet uploaded
        self.next_upload_try = 0.0
        self.upload_error = ""
        self.api_failures = 0  # consecutive
        self.session_accepted = 0
        self.started = time.monotonic()
        self.topic = ""
        self.status = f"Starting... ({len(self.seen)} prompts already seen)"
        self.live = None

    def stop(self, *_):
        self.running = False
        # A second Ctrl+C interrupts immediately; local data stays intact.
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def pause(self, seconds: float) -> None:
        """Sleep, but wake up promptly when asked to stop."""
        end = time.monotonic() + seconds
        while self.running and time.monotonic() < end:
            time.sleep(0.25)

    def render(self) -> Panel:
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan", justify="right")
        table.add_column(style="white")

        elapsed = time.monotonic() - self.started
        rate = self.session_accepted / (elapsed / 3600) if elapsed > 0 else 0
        reasons = self.stats.get("skip_reasons", {})

        table.add_row("Generated", str(self.stats.get("total_generated", 0)))
        table.add_row("Accepted", str(self.stats.get("total_accepted", 0)))
        table.add_row("Skipped", str(self.stats.get("total_skipped", 0)))
        for reason, count in sorted(reasons.items(), key=lambda r: -r[1]):
            table.add_row("", Text(f"{count} {reason}", style="dim"))
        table.add_row("Prompts used", f"{len(self.seen & self.prompts)} / {len(self.prompts)}")
        table.add_row("Pending", f"{self.pending} (uploads every {UPLOAD_EVERY})")
        table.add_row("Uploads", str(self.stats.get("total_uploads", 0)))
        table.add_row("Last upload", self.stats.get("last_upload") or "—")
        if self.upload_error:
            table.add_row("Upload error", Text(self.upload_error, style="red"))
        cost = f"${generator.spend.usd:.4f}"
        if self.session_accepted:
            cost += f" (${1000 * generator.spend.usd / self.session_accepted:.3f} per 1,000 pairs)"
        table.add_row("Cost this run", cost)
        table.add_row("Rate", f"{rate:.1f} examples/hr")
        table.add_row("Elapsed", format_elapsed(elapsed))
        table.add_row("Topic", self.topic or "—")
        table.add_row("Status", Text(self.status, style="bold yellow"))

        return Panel(table, title="[bold green]Project Silkworm[/bold green]", border_style="green")

    def set_status(self, status: str) -> None:
        self.status = status
        if self.live:
            self.live.update(self.render())

    def record_skip(self, reason: str) -> None:
        self.stats["total_skipped"] = self.stats.get("total_skipped", 0) + 1
        reasons = self.stats.setdefault("skip_reasons", {})
        reasons[reason] = reasons.get(reason, 0) + 1
        save_stats(self.stats)

    def upload(self) -> bool:
        """Upload everything accepted so far. On failure, keep it for a later try."""
        self.set_status("Uploading to Hugging Face...")
        try:
            upload_to_hub(self.stats)
        except Exception as e:
            self.upload_error = f"{type(e).__name__}: {e}"
            self.next_upload_try = time.monotonic() + UPLOAD_RETRY_SECONDS
            return False
        self.upload_error = ""
        self.pending = 0
        return True

    def step(self) -> None:
        """Generate one pair, and upload if a batch is due."""
        if MAX_SPEND_USD and generator.spend.usd >= MAX_SPEND_USD:
            raise FatalAPIError(f"MAX_SPEND_USD reached (${MAX_SPEND_USD:g})")
        sample = sample_prompt(self.topic_use, self.seen)
        if sample is None:
            self.set_status("Every prompt has been used. Add topics or templates to continue.")
            self.running = False
            return
        self.topic, prompt = sample
        self.set_status(f"Generating responses for: {self.topic}...")

        style = "vague" if random.random() < VAGUE_SHARE else "terse"
        try:
            chosen, rejected, style = generate_responses(prompt, style)
        except PairRejected as e:
            self.api_failures = 0
            self.stats["total_generated"] = self.stats.get("total_generated", 0) + 1
            self.record_skip(str(e))
            self.set_status(f"Skipped ({e})")
            return
        except APIError as e:
            self.api_failures += 1
            self.record_skip("API error")
            delay = min(5 * 2 ** (self.api_failures - 1), MAX_BACKOFF_SECONDS)
            self.set_status(f"API error: {e}. Retrying in {delay}s")
            self.pause(delay)
            return

        self.api_failures = 0
        save_example({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "topic": self.topic,
            "category": CATALOG[self.topic][0],
            "rejected_type": style,
            "model": HF_MODEL,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self.seen.add(prompt)
        self.topic_use[self.topic] += 1
        self.pending += 1
        self.session_accepted += 1
        self.stats["total_generated"] = self.stats.get("total_generated", 0) + 1
        self.stats["total_accepted"] = self.stats.get("total_accepted", 0) + 1
        save_stats(self.stats)
        self.set_status(f"Saved pair for: {self.topic}")

        if self.pending >= UPLOAD_EVERY and time.monotonic() >= self.next_upload_try:
            self.upload()

    def run(self) -> int:
        """Run until stopped and return a process exit code."""
        error = ""
        with Live(self.render(), refresh_per_second=2, console=console) as self.live:
            while self.running:
                try:
                    self.step()
                    self.pause(REQUEST_DELAY)
                except FatalAPIError as e:
                    error = str(e)
                    self.running = False
                except Exception as e:  # e.g. disk full: show it and keep trying
                    self.set_status(f"Error: {type(e).__name__}: {e}")
                    self.pause(5)
            if self.pending:
                self.upload()
            self.set_status(error or "Stopped")
        self.live = None

        if error:
            console.print(f"[bold red]Stopped:[/bold red] {error}", highlight=False)
        if self.upload_error:
            console.print(
                "[bold red]Final upload failed.[/bold red] The pairs are saved in data/ "
                "and will be included in the next upload."
            )
        console.print(
            f"\n[bold green]Done.[/bold green] "
            f"Accepted: {self.stats.get('total_accepted', 0)} | "
            f"Generated: {self.stats.get('total_generated', 0)} | "
            f"Uploads: {self.stats.get('total_uploads', 0)}"
        )
        return 1 if error or self.upload_error else 0


def main() -> int:
    problems = config_problems()
    if problems:
        console.print("[bold red]Fix .env before starting:[/bold red]")
        for problem in problems:
            console.print(f"  - {problem}", markup=False)
        return 2

    lock = acquire_lock()
    if lock is None:
        console.print("[bold red]Another run is already using data/.[/bold red] Stop it first.")
        return 2

    with lock:
        pipeline = Pipeline()
        signal.signal(signal.SIGINT, pipeline.stop)
        signal.signal(signal.SIGTERM, pipeline.stop)
        return pipeline.run()


if __name__ == "__main__":
    sys.exit(main())
