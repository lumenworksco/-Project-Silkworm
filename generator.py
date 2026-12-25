import random
import threading
import time

from huggingface_hub import InferenceClient

from config import (
    HF_TOKEN, HF_MODEL, HF_ROUTING,
    HELPFUL_SYSTEM, TERSE_SYSTEM, VAGUE_SYSTEM, VAGUE_FORMATTED,
    MIN_CHOSEN_LENGTH, MIN_REJECTED_LENGTH,
    MAX_CHOSEN_TOKENS, MAX_REJECTED_TOKENS, REQUEST_TIMEOUT,
)

_model = f"{HF_MODEL}:{HF_ROUTING}" if HF_ROUTING and ":" not in HF_MODEL else HF_MODEL
client = InferenceClient(model=_model, token=HF_TOKEN, timeout=REQUEST_TIMEOUT)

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


def _chat(system: str, prompt: str, max_tokens: int) -> tuple[str, bool]:
    """Return (text, truncated), where truncated means the token cap was hit."""
    error = "empty response"
    for attempt in range(_MAX_RETRIES):
        if attempt:
            time.sleep(2 ** attempt)
        try:
            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.7,
            )
            spend.add(response)
            choice = response.choices[0]
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in _FATAL_STATUS:
                raise FatalAPIError(_FATAL_STATUS[status]) from e
            error = f"{type(e).__name__} (HTTP {status})" if status else type(e).__name__
            continue
        text = (choice.message.content or "").strip()
        if text:
            return text, choice.finish_reason == "length"
    raise APIError(error)


def generate_chosen(prompt: str) -> str:
    text, truncated = _chat(HELPFUL_SYSTEM, prompt, MAX_CHOSEN_TOKENS)
    if truncated:
        raise PairRejected("chosen truncated")
    if len(text) < MIN_CHOSEN_LENGTH:
        raise PairRejected("chosen too short")
    return text


def generate_terse(prompt: str) -> str:
    text, truncated = _chat(TERSE_SYSTEM, prompt, MAX_REJECTED_TOKENS)
    if truncated:
        raise PairRejected("rejected truncated")
    if len(text) < MIN_REJECTED_LENGTH:
        raise PairRejected("rejected too short")
    return text


def generate_vague(prompt: str, chosen: str) -> str:
    """Return a hollow answer about as long as the chosen one."""
    # The model undershoots the word count by about 10%, so ask for a little more.
    system = VAGUE_SYSTEM.format(words=round(len(chosen.split()) * 1.12))
    if random.random() < 0.5:
        system += VAGUE_FORMATTED
    text, truncated = _chat(system, prompt, MAX_CHOSEN_TOKENS)
    if truncated:
        raise PairRejected("rejected truncated")
    if not 0.5 <= len(text) / len(chosen) <= 2:
        raise PairRejected("rejected length mismatch")
    return text


def generate_responses(prompt: str, style: str = "terse") -> tuple[str, str]:
    """Return (chosen, rejected), or raise PairRejected / APIError / FatalAPIError."""
    if style == "vague":
        chosen = generate_chosen(prompt)
        rejected = generate_vague(prompt, chosen)
    else:
        # The terse answer costs a few tokens and is the one that usually fails
        # the filter, so check it before paying for the long answer.
        rejected = generate_terse(prompt)
        chosen = generate_chosen(prompt)
    if chosen == rejected:
        raise PairRejected("identical")
    return chosen, rejected
