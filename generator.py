import re
import threading
import time

from huggingface_hub import InferenceClient

from config import (
    HF_TOKEN, HF_MODEL, HF_ROUTING,
    HELPFUL_SYSTEM, TERSE_SYSTEM, VAGUE_SYSTEM,
    MIN_CHOSEN_LENGTH, MIN_REJECTED_LENGTH,
    MAX_CHOSEN_TOKENS, MAX_REJECTED_TOKENS, REQUEST_TIMEOUT,
)
from tasks import is_correct


def make_client(model: str) -> InferenceClient:
    if HF_ROUTING and ":" not in model:
        model = f"{model}:{HF_ROUTING}"
    return InferenceClient(model=model, token=HF_TOKEN, timeout=REQUEST_TIMEOUT)


client = make_client(HF_MODEL)

_MAX_RETRIES = 3

# Retrying cannot fix these, and neither can moving on to another prompt.
_FATAL_STATUS = {
    401: "Hugging Face rejected the token (401). Check HF_TOKEN.",
    402: "Hugging Face inference credits are exhausted (402).",
    403: "The token is not allowed to use this model (403).",
    404: f"Model not found or not served (404): {HF_MODEL}",
}


class Spend:
    """Running inference cost, as reported by the API. Safe to use from threads."""

    def __init__(self):
        self.usd = 0.0
        self._lock = threading.Lock()

    def add(self, response) -> None:
        cost = getattr(getattr(response, "usage", None), "cost", None) or 0
        with self._lock:
            self.usd += cost


spend = Spend()


class PairRejected(Exception):
    """The pair failed the quality filter; the message is the reason."""


class APIError(Exception):
    """A call failed after all retries; a later prompt may still work."""


class FatalAPIError(Exception):
    """The API will keep failing until the user changes something."""


def request(system: str, prompt: str, max_tokens: int, api=None, **options):
    """Return the raw response, retrying transient failures."""
    error = "empty response"
    for attempt in range(_MAX_RETRIES):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            response = (api or client).chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.7,
                **options,
            )
            spend.add(response)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in _FATAL_STATUS:
                raise FatalAPIError(_FATAL_STATUS[status]) from e
            error = f"{type(e).__name__} (HTTP {status})" if status else type(e).__name__
            continue
        choice = response.choices[0]
        # An empty answer that hit the cap would do so again, and cost the same again.
        if (choice.message.content or "").strip() or choice.finish_reason == "length":
            return response
    raise APIError(error)


def _chat(system: str, prompt: str, max_tokens: int) -> tuple[str, bool]:
    """Return (text, truncated), where truncated means the token cap was hit."""
    choice = request(system, prompt, max_tokens).choices[0]
    return (choice.message.content or "").strip(), choice.finish_reason == "length"


def normalize_markdown(text: str) -> str:
    """Remove divider lines and make the top heading level ###, outside code blocks.

    Expert and vague answers differ in both, which would give the rejected side away.
    """
    lines, prose, in_code = text.split("\n"), [], False
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code:
            prose.append(i)

    levels = [len(m[1]) for i in prose if (m := re.match(r"(#{1,6}) ", lines[i]))]
    shift = 3 - min(levels, default=3)
    drop = set()
    for i in prose:
        # Without a blank line above, dashes turn that line into a heading.
        if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", lines[i]) and (i == 0 or not lines[i - 1].strip()):
            drop.update({i, i + 1} if lines[i + 1:i + 2] == [""] else {i})
        elif m := re.match(r"(#{1,6}) ", lines[i]):
            lines[i] = "#" * min(len(m[1]) + shift, 6) + lines[i][len(m[1]):]
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip()


def generate_chosen(prompt: str) -> str:
    text, truncated = _chat(HELPFUL_SYSTEM, prompt, MAX_CHOSEN_TOKENS)
    if truncated:
        raise PairRejected("chosen truncated")
    if len(text) < MIN_CHOSEN_LENGTH:
        raise PairRejected("chosen too short")
    if is_correct(prompt, text) is False:
        raise PairRejected("wrong maths answer")
    return normalize_markdown(text)


def generate_terse(prompt: str) -> str:
    text, truncated = _chat(TERSE_SYSTEM, prompt, MAX_REJECTED_TOKENS)
    if truncated:
        raise PairRejected("rejected truncated")
    if len(text) < MIN_REJECTED_LENGTH:
        raise PairRejected("rejected too short")
    return text


def strip_title(text: str) -> str:
    """Drop leading headings. Vague answers open with one and expert answers rarely
    do, so keeping them would give the rejected side away."""
    return re.sub(r"\A(?:\s*(?:#{1,6} .*|-{3,}|\*{3,})(?:\n|\Z))+", "", text).strip()


def generate_vague(prompt: str, chosen: str) -> str:
    """Return a hollow answer about as long as the chosen one."""
    # The model lands a few percent short of the word count, so ask for a bit more.
    system = VAGUE_SYSTEM.format(words=round(len(chosen.split()) * 1.05))
    text, truncated = _chat(system, prompt, MAX_CHOSEN_TOKENS)
    text = normalize_markdown(strip_title(text))
    if truncated:
        raise PairRejected("rejected truncated")
    if not 0.5 <= len(text) / len(chosen) <= 2:
        raise PairRejected("rejected length mismatch")
    return text


def generate_responses(prompt: str, style: str = "terse") -> tuple[str, str, str]:
    """Return (chosen, rejected, style), or raise PairRejected / APIError / FatalAPIError.

    The returned style is "terse" when a vague answer was asked for but failed.
    """
    if style == "vague":
        chosen = generate_chosen(prompt)
        try:
            rejected = generate_vague(prompt, chosen)
        except (PairRejected, APIError):
            # The long answer is already paid for; a terse one costs almost nothing.
            style, rejected = "terse", generate_terse(prompt)
    else:
        # The terse answer costs a few tokens and is the one that usually fails
        # the filter, so check it before paying for the long answer.
        rejected = generate_terse(prompt)
        chosen = generate_chosen(prompt)
    if chosen == rejected:
        raise PairRejected("identical")
    return chosen, rejected, style
