import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest

import audit
import compare
import config
import generator
import main
import repair
import tasks
import topics
import uploader

ROW = {"prompt": "p", "chosen": "c", "rejected": "r", "topic": "t", "timestamp": "now"}
GOOD = "a" * generator.MIN_CHOSEN_LENGTH
TERSE = "b" * generator.MIN_REJECTED_LENGTH


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Keep every test away from the real data/, the network and real sleeps."""
    for name, filename in {
        "PENDING_PATH": "pending.jsonl", "BAD_LINES_PATH": "pending.bad.jsonl",
        "LOCAL_DATA_PATH": "dataset.parquet", "STATS_PATH": "stats.json", "LOCK_PATH": ".lock",
        "ARCHIVE_PATH": "archive/superseded.parquet",
        "COMPARISON_PATH": "comparison/answers.parquet",
    }.items():
        monkeypatch.setattr(uploader, name, tmp_path / filename)
    for name in ("LOCAL_DATA_PATH", "ARCHIVE_PATH"):
        monkeypatch.setattr(repair, name, getattr(uploader, name))
    for name in ("LOCAL_DATA_PATH", "COMPARISON_PATH"):
        monkeypatch.setattr(compare, name, getattr(uploader, name))
    monkeypatch.setattr(repair, "REPAIRS_PATH", tmp_path / "repairs.jsonl")
    monkeypatch.setattr(generator, "spend", generator.Spend())
    monkeypatch.setattr(uploader, "api", SimpleNamespace(create_commit=lambda **kw: None))
    monkeypatch.setattr(generator, "client", None)
    monkeypatch.setattr(generator.time, "sleep", lambda s: None)
    return tmp_path


# --- topics ---

def test_sample_prompt_contains_topic():
    for _ in range(50):
        topic, prompt = topics.sample_prompt()
        assert prompt in topics.CATALOG[topic][1]


def test_templates_format_cleanly():
    for template in topics.PROMPT_TEMPLATES:
        assert "{topic}" in template
        assert "{" not in template.format(topic="x")


def test_sample_prompt_only_returns_unseen():
    prompts = topics.all_prompts()
    last = next(iter(prompts))
    assert topics.sample_prompt({}, prompts - {last})[1] == last
    assert topics.sample_prompt({}, prompts) is None


def test_sampling_prefers_least_used_topics(monkeypatch):
    monkeypatch.setattr(topics, "CATALOG", {t: ("x", topics.prompts_for(t)) for t in ("gravity", "inertia")})
    assert topics.sample_prompt({"gravity": 3})[0] == "inertia"


def test_task_prompts_are_unique_and_filled_in():
    prompts = [p for ts in tasks.TASKS.values() for ps in ts.values() for p in ps]
    assert len(prompts) == len(set(prompts))
    assert not [p for p in prompts if "{x}" in p]
    assert set(prompts) <= topics.all_prompts()


def test_buggy_snippets_are_valid_python():
    for snippet in tasks._BUGS.values():
        compile(snippet, "snippet", "exec")


def test_discount_answers_do_not_depend_on_rounding_halves():
    for prompt, answer in tasks._MATHS["discounts and tax"].items():
        price, discount, tax = map(int, re.findall(r"\d+", prompt)[:3])
        assert price * (100 - discount) * (100 + tax) % 100 != 50, prompt


def test_maths_prompts_do_not_contain_their_answer():
    assert not [prompt for prompt in tasks.ANSWERS if tasks.is_correct(prompt, prompt)]


def test_maths_answers_are_checked(monkeypatch):
    prompt = next(p for p, a in tasks.ANSWERS.items() if a == 2433.31)  # 2000 * 1.04 ** 5
    assert tasks.is_correct(prompt, "You end up with **$2,433.31**.")
    for number in (r"2{,}433.31", r"2,\!433.31", r"2\,433.31", "2\u202f433.31"):
        assert tasks.is_correct(prompt, f"${number}$"), number
    assert tasks.is_correct(prompt, "You end up with $2,400.") is False
    assert tasks.is_correct("Explain gravity to me.", "42") is None
    _fake_client(monkeypatch, (GOOD, "stop"))
    with pytest.raises(generator.PairRejected, match="wrong maths"):
        generator.generate_chosen(prompt)


@pytest.mark.parametrize("topic, singular", [
    ("photosynthesis", True), ("game theory", True), ("economics", True),
    ("black holes", False), ("the moons of Jupiter", False), ("how to cook", False), ("war and peace", False),
])
def test_ungrammatical_prompts_are_left_out(topic, singular):
    assert (f"How does {topic} work?" in topics.prompts_for(topic)) is singular


# --- generator ---

def _fake_client(monkeypatch, *replies):
    """Each reply is an exception to raise or a (text, finish_reason) pair."""
    calls = []
    queue = iter(replies)

    def chat_completion(**kwargs):
        calls.append(kwargs)
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
        ])

    monkeypatch.setattr(generator, "client", SimpleNamespace(chat_completion=chat_completion))
    return calls


def _http_error(status):
    error = RuntimeError("boom")
    error.response = SimpleNamespace(status_code=status)
    return error


def test_accepts_good_pair(monkeypatch):
    _fake_client(monkeypatch, (TERSE, "stop"), (GOOD, "stop"))
    assert generator.generate_responses("q") == (GOOD, TERSE, "terse")


@pytest.mark.parametrize("replies, reason", [
    ([(TERSE[:-1], "stop")], "rejected too short"),
    ([(TERSE, "length")], "rejected truncated"),
    ([(TERSE, "stop"), (GOOD[:-1], "stop")], "chosen too short"),
    ([(TERSE, "stop"), (GOOD, "length")], "chosen truncated"),
    ([(GOOD, "stop"), (GOOD, "stop")], "identical"),
])
def test_quality_filter(monkeypatch, replies, reason):
    calls = _fake_client(monkeypatch, *replies)
    with pytest.raises(generator.PairRejected, match=reason):
        generator.generate_responses("q")
    assert len(calls) == len(replies)  # no long answer once the terse one fails


def test_vague_answer_matches_chosen_length(monkeypatch):
    calls = _fake_client(monkeypatch, ("word " * 100, "stop"), ("filler " * 80, "stop"))
    generator.generate_responses("q", "vague")
    assert "about 105 words" in calls[1]["messages"][0]["content"]


def test_vague_answer_of_wrong_length_is_rejected(monkeypatch):
    _fake_client(monkeypatch, (GOOD[:50], "stop"))
    with pytest.raises(generator.PairRejected, match="length mismatch"):
        generator.generate_vague("q", GOOD)


def test_spend_adds_reported_cost():
    generator.spend.add(SimpleNamespace(usage=SimpleNamespace(cost=0.25)))
    generator.spend.add(SimpleNamespace(usage=None))  # provider reports no cost
    assert generator.spend.usd == 0.25


def test_normalize_markdown():
    text = "Intro\n\n---\n\n## A\n### B\n\n```\n# comment\n\n---\n```\n\n***"
    assert generator.normalize_markdown(text) == "Intro\n\n### A\n#### B\n\n```\n# comment\n\n---\n```"
    assert generator.normalize_markdown("Setext\n---\nBody") == "Setext\n---\nBody"


def test_failed_vague_answer_falls_back_to_terse(monkeypatch):
    calls = _fake_client(monkeypatch, (GOOD, "stop"), ("x", "stop"), (TERSE, "stop"))
    assert generator.generate_responses("q", "vague") == (GOOD, TERSE, "terse")
    assert len(calls) == 3  # the chosen answer is not paid for twice


@pytest.mark.parametrize("text, expected", [
    ("# Title\n\nBody.\n## Section", "Body.\n## Section"),
    ("# Title\n\n---\n## 1. Intro\nBody.", "Body."),
    ("Body.\n# Later", "Body.\n# Later"),
    ("#hashtag start", "#hashtag start"),
])
def test_strip_title(text, expected):
    assert generator.strip_title(text) == expected


def test_retries_then_succeeds(monkeypatch):
    _fake_client(monkeypatch, _http_error(503), ("", "stop"), (TERSE, "stop"), (GOOD, "stop"))
    assert generator.generate_responses("q") == (GOOD, TERSE, "terse")


def test_empty_answer_at_the_cap_is_not_paid_for_again(monkeypatch):
    calls = _fake_client(monkeypatch, ("", "length"))
    with pytest.raises(generator.PairRejected, match="chosen truncated"):
        generator.generate_chosen("q")
    assert len(calls) == 1


def test_gives_up_after_retries(monkeypatch):
    calls = _fake_client(monkeypatch, *[_http_error(429)] * 5)
    with pytest.raises(generator.APIError, match="429"):
        generator.generate_responses("q")
    assert len(calls) == generator._MAX_RETRIES


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_fatal_errors_are_not_retried(monkeypatch, status):
    calls = _fake_client(monkeypatch, _http_error(status))
    with pytest.raises(generator.FatalAPIError):
        generator.generate_responses("q")
    assert len(calls) == 1


# --- storage ---

def test_consolidate_merges_and_clears_pending(isolated):
    uploader.save_example(ROW)
    uploader.save_example({**ROW, "prompt": "p2"})
    assert uploader.consolidate() == 2
    assert not uploader.PENDING_PATH.exists()
    uploader.save_example({**ROW, "prompt": "p3"})
    assert uploader.consolidate() == 1
    assert uploader.load_seen_prompts() == {"p", "p2", "p3"}
    assert not list(isolated.glob("*.tmp"))


def test_consolidate_does_not_add_rows_twice():
    # Same state as a crash between writing the parquet and clearing pending.
    uploader.save_example(ROW)
    uploader.consolidate()
    uploader.save_example(ROW)
    assert uploader.consolidate() == 0
    assert len(pd.read_parquet(uploader.LOCAL_DATA_PATH)) == 1


def test_seen_prompts_include_pending():
    uploader.save_example(ROW)
    assert uploader.load_seen_prompts() == {"p"}
    assert uploader.count_pending() == 1


def test_broken_pending_line_is_set_aside():
    uploader.save_example(ROW)
    with open(uploader.PENDING_PATH, "a") as f:
        f.write('{"prompt": "cut o')
    assert uploader.consolidate() == 1
    assert uploader.BAD_LINES_PATH.read_text() == '{"prompt": "cut o\n'


def test_stats_round_trip():
    stats = uploader.load_stats()
    stats["total_accepted"] = 3
    uploader.save_stats(stats)
    assert uploader.load_stats() == stats
    assert json.loads(uploader.STATS_PATH.read_text())["total_accepted"] == 3


@pytest.mark.skipif(uploader.fcntl is None, reason="needs fcntl")
def test_lock_is_exclusive():
    first = uploader.acquire_lock()
    assert uploader.acquire_lock() is None
    first.close()
    second = uploader.acquire_lock()
    assert second is not None
    second.close()


# --- main loop ---

@pytest.fixture
def pipeline(monkeypatch):
    p = main.Pipeline()
    monkeypatch.setattr(p, "pause", lambda s: None)
    monkeypatch.setattr(main, "generate_responses", lambda prompt, style: (GOOD, TERSE, style))
    return p


def _raiser(error):
    def raise_it(*args, **kwargs):
        raise error
    return raise_it


def test_uploads_when_batch_is_full(monkeypatch, pipeline):
    monkeypatch.setattr(main, "UPLOAD_EVERY", 2)
    pipeline.step()
    assert (pipeline.pending, pipeline.stats["total_uploads"]) == (1, 0)
    pipeline.step()
    assert (pipeline.pending, pipeline.stats["total_uploads"]) == (0, 1)


def test_failed_upload_keeps_pairs_and_waits(monkeypatch, pipeline):
    monkeypatch.setattr(main, "UPLOAD_EVERY", 1)
    attempts = []

    def fail(**kwargs):
        attempts.append(1)
        raise OSError("offline")

    monkeypatch.setattr(uploader.api, "create_commit", fail)
    pipeline.step()
    pipeline.step()
    assert len(attempts) == 1  # the second step waits before trying again
    assert pipeline.pending == 2
    assert "offline" in pipeline.upload_error
    assert len(uploader.load_seen_prompts()) == 2


def test_skips_are_counted_by_reason(monkeypatch, pipeline):
    monkeypatch.setattr(main, "generate_responses", _raiser(generator.PairRejected("chosen truncated")))
    pipeline.step()
    pipeline.step()
    assert uploader.load_stats()["skip_reasons"] == {"chosen truncated": 2}


def test_fatal_error_stops_run_but_uploads_pending(monkeypatch, pipeline):
    pipeline.step()
    monkeypatch.setattr(main, "generate_responses", _raiser(generator.FatalAPIError("no credits")))
    assert pipeline.run() == 1
    assert pipeline.stats["total_uploads"] == 1


def test_spending_cap_stops_run(monkeypatch, pipeline):
    monkeypatch.setattr(main, "MAX_SPEND_USD", 0.5)
    generator.spend.usd = 0.5
    assert pipeline.run() == 1
    assert pipeline.session_accepted == 0


def test_stops_when_prompts_run_out(pipeline):
    pipeline.seen = topics.all_prompts()
    assert pipeline.run() == 0


def test_elapsed_does_not_wrap_after_a_day():
    assert main.format_elapsed(90_061) == "25:01:01"


def test_config_problems(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "")
    monkeypatch.setattr(config, "HF_DATASET_REPO", "no-slash")
    assert len(config.config_problems()) == 2
    monkeypatch.setattr(config, "HF_TOKEN", "hf_x")
    monkeypatch.setattr(config, "HF_DATASET_REPO", "user/repo")
    assert config.config_problems() == []


# --- repair ---

def test_repair_replaces_legacy_rows_and_archives_them(monkeypatch):
    legacy = {**ROW, "chosen": "cut o", "rejected": TERSE}
    new = {**ROW, "prompt": "p2", "rejected_type": "terse"}
    uploader.write_parquet(pd.DataFrame([legacy, new]), uploader.LOCAL_DATA_PATH)
    monkeypatch.setattr(generator, "generate_chosen", lambda prompt: GOOD)
    monkeypatch.setattr(generator, "generate_vague", lambda prompt, chosen: "vague")
    monkeypatch.setattr(repair, "VAGUE_SHARE", 1)

    assert repair.generate(workers=2) == ""
    assert repair.apply() == 1
    df = pd.read_parquet(uploader.LOCAL_DATA_PATH).set_index("prompt")
    assert df.loc["p", ["chosen", "rejected", "rejected_type"]].tolist() == [GOOD, "vague", "vague"]
    assert df.loc["p", "model"] == config.HF_MODEL
    assert df.loc["p2", "chosen"] == ROW["chosen"]
    assert pd.read_parquet(uploader.ARCHIVE_PATH)["chosen"].tolist() == ["cut o"]
    assert repair.apply() == 0  # running it again changes nothing


def test_repair_resumes_after_interruption(monkeypatch):
    rows = [{**ROW, "prompt": p, "rejected": TERSE} for p in ("a", "b")]
    uploader.write_parquet(pd.DataFrame(rows), uploader.LOCAL_DATA_PATH)
    repair.REPAIRS_PATH.write_text(json.dumps(rows[0]) + '\n{"prompt": "b", "cho')
    asked = []
    monkeypatch.setattr(generator, "generate_chosen", lambda prompt: asked.append(prompt) or GOOD)
    monkeypatch.setattr(generator, "generate_terse", lambda prompt: TERSE)
    monkeypatch.setattr(repair, "VAGUE_SHARE", 0)
    repair.generate(workers=1)
    assert asked == ["b"]
    assert set(repair.load_repairs()) == {"a", "b"}


def test_repair_stops_on_fatal_error(monkeypatch):
    uploader.write_parquet(pd.DataFrame([ROW]), uploader.LOCAL_DATA_PATH)
    monkeypatch.setattr(generator, "generate_chosen", _raiser(generator.FatalAPIError("no credits")))
    monkeypatch.setattr(repair, "VAGUE_SHARE", 1)
    assert repair.generate(workers=1) == "no credits"


# --- compare ---

def _comparison_setup(monkeypatch, request):
    prompts = [topics.CATALOG[t][1][0] for t in ("black holes", "binary search")]
    uploader.write_parquet(pd.DataFrame([
        {**ROW, "prompt": p, "topic": t, "chosen": "from dataset", "model": "base"}
        for p, t in zip(prompts, ("black holes", "binary search"))
    ]), uploader.LOCAL_DATA_PATH)
    monkeypatch.setattr(compare, "maths_prompts", lambda: [])
    monkeypatch.setattr(compare, "MODELS", {"m1": {}, "m2": {}})
    monkeypatch.setattr(generator, "make_client", lambda model: model)
    monkeypatch.setattr(generator, "request", request)


def _reply(cost=0.1):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="stop")],
        usage=SimpleNamespace(cost=cost, completion_tokens=5))


def test_compare_collects_every_model_once(monkeypatch):
    asked = []
    _comparison_setup(monkeypatch, lambda s, p, n, api, **o: asked.append((api, p)) or _reply())
    assert compare.collect(None, 2) == ""
    assert compare.load().groupby("model").size().to_dict() == {"base": 2, "m1": 2, "m2": 2}
    assert compare.load()["category"].notna().all()
    compare.collect(None, 2)
    assert len(asked) == 4  # nothing is paid for twice
    compare.report()


def test_compare_keeps_paid_answers_when_the_cap_is_reached(monkeypatch):
    def request(*args, **options):
        generator.spend.add(_reply())
        return _reply()
    _comparison_setup(monkeypatch, request)
    monkeypatch.setattr(compare, "MAX_SPEND_USD", 0.05)
    assert "MAX_SPEND_USD" in compare.collect(None, 1)
    paid = compare.load()["cost_usd"].notna().sum()
    assert paid == round(generator.spend.usd / 0.1)


def test_card_lists_comparison_only_when_it_exists(monkeypatch):
    sent = []
    monkeypatch.setattr(uploader.api, "create_commit", lambda **kw: sent.append(
        {o.path_in_repo: o.path_or_fileobj for o in kw["operations"]}))
    uploader.write_parquet(pd.DataFrame([ROW]), uploader.LOCAL_DATA_PATH)
    uploader.publish("a")
    uploader.write_parquet(pd.DataFrame([ROW]), uploader.COMPARISON_PATH)
    uploader.publish("b")
    assert b"config_name: comparison" not in sent[0]["README.md"]
    assert b"config_name: comparison" in sent[1]["README.md"]
    assert "comparison/answers.parquet" in sent[1]


def test_compare_asks_every_model_the_maths_prompts(monkeypatch):
    _comparison_setup(monkeypatch, lambda *a, **o: _reply())
    monkeypatch.setattr(compare, "maths_prompts", lambda: [(next(iter(tasks.ANSWERS)), "remainders")])
    compare.collect(0, 1)
    table = compare.load()
    assert set(table["model"]) == {config.HF_MODEL, "m1", "m2"}
    assert not table["correct"].any()


# --- audit ---

@pytest.mark.parametrize("text, cut", [
    ("A full sentence.", False), ("Ends in bold**", False), ("(aside)\n", False),
    ("cut off in the mid", True), ("one, two,", True),
])
def test_looks_truncated(text, cut):
    assert audit.looks_truncated(text) is cut


def test_audit_export_keeps_only_complete_pairs(isolated, monkeypatch):
    source, out = isolated / "in.parquet", isolated / "out.parquet"
    pd.DataFrame([
        {**ROW, "chosen": "Done.", "rejected": "Yes."},
        {**ROW, "prompt": "p2", "chosen": "Not do", "rejected": "Yes."},
    ]).to_parquet(source)
    monkeypatch.setattr("sys.argv", ["audit.py", "--input", str(source), "--export", str(out)])
    audit.main()
    assert pd.read_parquet(out)["prompt"].tolist() == ["p"]
    assert len(pd.read_parquet(source)) == 2


# --- train (needs requirements-train.txt, so CI skips it) ---

def test_training_tests_hide_nothing_in_the_style():
    train = pytest.importorskip("train", exc_type=ImportError)
    assert train.change_result("It is 1,453, so 1453. Not 145.", 1453) == "It is 1,553, so 1553. Not 145."
    prompt = next(p for p, a in tasks.ANSWERS.items() if a == 2433.31)
    topic = next(t for t in topics.CATALOG if train.is_held_out(t))
    pairs = pd.DataFrame([{**ROW, "topic": topic, "rejected_type": kind} for kind in ("vague", "terse")])
    answers = pd.DataFrame([
        {"prompt": prompt, "model": "a", "response": "You get $2,433.31.", "finished": True, "correct": True},
        {"prompt": prompt, "model": "b", "response": "You get $9.", "finished": True, "correct": False},
    ])
    built = train.build_tests(pairs, answers, 5)
    assert built["real mistakes"] == [(prompt, "You get $2,433.31.", "You get $9.")]
    assert built["changed result"] == [(prompt, "You get $2,433.31.", "You get $2,533.31.")]
    assert len(built["vague"]) == len(built["terse"]) == 1
