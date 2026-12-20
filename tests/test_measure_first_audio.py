"""`scripts/measure_first_audio.py` against a stand-in back end (`httpx.MockTransport`), and
`loadtest/locustfile.py` with Locust stood in for. No model, no voice tool, no network."""

import importlib.util
import json
import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import httpx
import measure_first_audio as mfa
import pytest

# The web app's sentence rule, ported. Each expected list is what `speech-text.ts` itself
# gave for the same text under Node on 17 December 2026.


@pytest.mark.parametrize(
    ("text", "final", "expected"),
    [
        ("It costs £1.50 a minute. Anything else?", False, ["It costs £1.50 a minute."]),
        ("It costs £1.50 a minute. Anything else?", True,
         ["It costs £1.50 a minute.", "Anything else?"]),
        ("One sentence only.", False, []),
        ("One sentence only.", True, ["One sentence only."]),
        ("Ask Dr. Smith. Then call.", True, ["Ask Dr. Smith.", "Then call."]),
        ("Use e.g. this one. Then stop.", True, ["Use e.g. this one.", "Then stop."]),
        ("it ends here. and goes on", True, ["it ends here. and goes on"]),
        ("1. First step\n2. Second step", False, ["1. First step"]),
        ("Hello _there_ friend! > quoted line\n# Heading\n- item one. Two", True,
         ["Hello there friend!", "quoted line", "Heading", "item one.", "Two"]),
        ("**Bold** and [a link](http://x.test/a(b)). Next.", True,
         ["Bold and a link.", "Next."]),
        ("```\ncode here\n```\nAfter.", True, ["After."]),
        ("| Plan | Price |\n|---|---|\n| Lite | £10 |", True, ["Plan, Price", "Lite, £10"]),
        ("Is it \\*really\\* free? Yes.", True, ["Is it *really* free?", "Yes."]),
        ("...", True, []),
    ],
)  # fmt: skip
def test_cut_sentences(text: str, final: bool, expected: list[str]) -> None:
    assert mfa.cut_sentences(text, final) == expected


def test_split_long_cuts_after_a_clause_or_between_words() -> None:
    text = "a" * 30 + ", " + "b" * 30
    assert mfa.split_long(text, 40) == ["a" * 30 + ",", "b" * 30]
    assert mfa.split_long("one two three four", 9) == ["one two", "three", "four"]
    assert mfa.split_long("x" * 12, 5) == ["xxxxx", "xxxxx", "xx"]
    assert mfa.split_long("short", 600) == ["short"]


def test_events_reads_server_sent_events() -> None:
    lines = ["event: status", 'data: {"phase": "thinking"}', "", "event: done", "data: {}", ""]
    assert list(mfa.events(iter(lines))) == [("status", {"phase": "thinking"}), ("done", {})]


def clock_from(*times: float) -> Any:
    ticks = iter(times)
    return lambda: next(ticks)


def test_first_sentence_waits_for_done_on_one_sentence_and_drops_a_withdrawn_reply() -> None:
    stream = [
        ("token", {"text": "Wrong. Withdrawn."}),
        ("reset", {}),
        ("token", {"text": "Mobile Plus is £20 a month."}),
        ("done", {"reply": "Mobile Plus is £20 a month.", "action": "reply"}),
    ]
    found = mfa.first_sentence(iter(stream), clock_from(1.0, 2.0))
    assert found["sentence"] == "Mobile Plus is £20 a month." and found["ready"] == 2.0
    two = [("token", {"text": "First. Second."}), ("done", {"reply": "First. Second."})]
    found = mfa.first_sentence(iter(two), clock_from(5.0))
    assert found["sentence"] == "First." and found["ready"] == 5.0
    assert mfa.first_sentence(iter([("error", {})]), clock_from())["ended"] == "error"
    assert mfa.first_sentence(iter([]), clock_from())["ended"] == "no closing event"


SERVED = {
    "status": "ok",
    "commit": "abc123",
    "chat_model": "qwen3:8b",
    "speech_engine": "whisper.cpp 1.9.5",
    "whisper_model_sha256": "made-up",
}


class Backend:
    """Stands in for the back end's chat and voice routes."""

    def __init__(self, transcript: str = "How much is Mobile Plus a month?") -> None:
        self.transcript = transcript
        self.spoken: list[str] = []
        self.sessions = 0
        self.status = {"transcribe": 200, "speak": 200}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/health":
            return httpx.Response(200, json=SERVED)
        if path == "/api/voice":
            return httpx.Response(
                200, json={"available": True, "max_speak_characters": 600, "max_audio_seconds": 30}
            )
        if path == "/api/chat/sessions":
            self.sessions += 1
            return httpx.Response(200, json={"session_id": f"s{self.sessions}"})
        if path.endswith("/voice/transcribe"):
            assert request.headers["content-type"] == "audio/wav"
            return httpx.Response(
                self.status["transcribe"], json={"text": self.transcript, "seconds": 0.4}
            )
        if path.endswith("/messages"):
            reply = "Mobile Plus costs £20 a month. Anything else?"
            body = (
                'event: status\ndata: {"phase": "searching"}\n\n'
                f"event: token\ndata: {json.dumps({'text': reply})}\n\n"
                f"event: done\ndata: {json.dumps({'reply': reply, 'action': 'reply'})}\n\n"
            )
            return httpx.Response(
                200, content=body.encode(), headers={"content-type": "text/event-stream"}
            )
        if path.endswith("/voice/speak"):
            self.spoken.append(json.loads(request.content)["text"])
            return httpx.Response(self.status["speak"], content=b"RIFF....WAVE")
        return httpx.Response(404)


def test_measure_one_sums_the_three_steps() -> None:
    backend = Backend()
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(backend)) as client:
        row = mfa.measure_one(client, b"RIFF", 600, clock_from(0.0, 0.5, 1.0, 3.0, 3.2, 4.0, 4.7))
    assert backend.spoken == ["Mobile Plus costs £20 a month."]
    assert row["transcribe_s"] == 0.5 and row["reply_s"] == 2.0
    assert row["first_speech_s"] == 0.7 and row["first_audio_s"] == 3.2
    assert row["reply_whole_s"] == 2.2 and "failed" not in row
    assert row["session_id"] == "s1"


def test_measure_one_records_failures() -> None:
    backend = Backend(transcript="  ")
    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(backend)) as client:
        assert mfa.measure_one(client, b"RIFF", 600)["failed"] == "empty_transcript"
        backend.transcript, backend.status["speak"] = "Hi", 429
        assert mfa.measure_one(client, b"RIFF", 600)["failed"] == "speak_http_429"


def test_measure_one_records_a_lost_connection_or_an_answer_that_is_not_json() -> None:
    def dropped(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            raise httpx.ReadError("connection lost", request=request)
        return Backend()(request)

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(dropped)) as client:
        row = mfa.measure_one(client, b"RIFF", 600)
    assert row["failed"] == "http_ReadError" and row["session_id"] == "s1"
    assert "transcript" in row

    def garbled(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/voice/transcribe"):
            return httpx.Response(200, content=b"<html>not json</html>")
        return Backend()(request)

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(garbled)) as client:
        assert mfa.measure_one(client, b"RIFF", 600)["failed"] == "answer_not_understood"


def test_plan_and_percentiles_leave_out_the_warm_up() -> None:
    assert mfa.plan(["q1", "q2"], 2, 1) == [
        ("q1", 0, True), ("q1", 0, False), ("q2", 0, False), ("q1", 1, False), ("q2", 1, False),
    ]  # fmt: skip
    rows = [{"warm_up": True, "first_audio_s": 99.0}] + [
        {"warm_up": False, "first_audio_s": float(v), "transcribe_s": 0.5} for v in (1, 2, 3)
    ]
    # A row that failed after transcribing counts for no part: every part is over the same rows.
    rows.append({"warm_up": False, "transcribe_s": 50.0, "failed": "speak_http_500"})
    assert mfa.percentiles(rows, "first_audio_s") == {"count": 3, "p50": 2.0, "p95": 2.9}
    assert mfa.percentiles(rows, "transcribe_s") == {"count": 3, "p50": 0.5, "p95": 0.5}


def test_main_runs_resumes_and_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    for name in ("q01", "q02"):
        (fixtures / f"{name}.wav").write_bytes(b"RIFF" + name.encode())
        (fixtures / f"{name}.txt").write_text("How much is Mobile Plus a month?\n")
    monkeypatch.setattr(mfa.provenance, "commit", lambda: "abc123")
    asked: list[tuple[list[str], str]] = []

    def digests(names: list[str], base_url: str) -> dict[str, str]:
        asked.append((names, base_url))
        return {name: "sha256:made-up" for name in names}

    monkeypatch.setattr(mfa.provenance, "model_digests", digests)
    out = tmp_path / "out"
    backend = Backend()
    arguments = ["--fixtures", str(fixtures), "--out", str(out), "--repeats", "2", "--warm-up", "1"]
    mfa.main(arguments, transport=httpx.MockTransport(backend))
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and rows[0]["warm_up"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["measured"] == 4 and summary["first_audio_s"]["count"] == 4
    assert summary["transcript_differs"] == 0
    record = json.loads((out / "run.json").read_text())
    assert record["settings"]["voice"]["available"]
    assert record["models"] == {"qwen3:8b": "sha256:made-up"}
    # The URL defaults to OLLAMA_URL where it is set, so only the model is checked.
    assert asked[0][0] == ["qwen3:8b"]
    assert record["settings"]["server_commit"] == "abc123"
    assert record["settings"]["served"]["whisper_model_sha256"] == "made-up"
    assert record["settings"]["fixtures_folder"] == str(fixtures)
    assert set(record["inputs"]) == {"q01.wav", "q02.wav", "q01.txt", "q02.txt"}
    assert summary["script_commit"] == "abc123"
    assert summary["server_commit"] == "abc123"
    environment = json.loads((out / "environment.json").read_text())
    assert environment["speech_engine"] == "whisper.cpp 1.9.5"
    assert all(row["session_id"].startswith("s") for row in rows)
    again = Backend()
    mfa.main(arguments, transport=httpx.MockTransport(again))
    assert again.sessions == 0


def test_main_tries_a_failed_measurement_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "q01.wav").write_bytes(b"RIFF")
    (fixtures / "q01.txt").write_text("How much is Mobile Plus a month?\n")
    monkeypatch.setattr(mfa.provenance, "commit", lambda: "abc123")
    monkeypatch.setattr(mfa.provenance, "model_digests", lambda names, url: {"qwen3:8b": "d"})
    out = tmp_path / "out"
    arguments = ["--fixtures", str(fixtures), "--out", str(out), "--repeats", "1", "--warm-up", "0"]
    failing = Backend()
    failing.status["speak"] = 500
    mfa.main(arguments, transport=httpx.MockTransport(failing))
    assert json.loads((out / "summary.json").read_text())["failed"] == {"speak_http_500": 1}
    working = Backend()
    mfa.main(arguments, transport=httpx.MockTransport(working))
    assert working.sessions == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["failed"] == {} and summary["first_audio_s"]["count"] == 1
    last = json.loads((out / "rows.jsonl").read_text().splitlines()[-1])
    assert last["earlier_failures"] == ["speak_http_500"]


def test_main_refuses_without_voice_or_a_clean_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = tmp_path / "f"
    fixtures.mkdir()
    (fixtures / "q.wav").write_bytes(b"RIFF")
    (fixtures / "q.txt").write_text("Hi")
    monkeypatch.setattr(mfa.provenance, "commit", lambda: "abc-changed")
    with pytest.raises(SystemExit, match="not at a commit"):
        mfa.main(["--fixtures", str(fixtures), "--out", str(tmp_path / "o")])
    monkeypatch.setattr(mfa.provenance, "commit", lambda: "abc123")
    elsewhere = httpx.MockTransport(
        lambda request: httpx.Response(200, json=SERVED | {"commit": "def456"})
    )
    with pytest.raises(SystemExit, match="not at this script's abc123"):
        mfa.main(["--fixtures", str(fixtures), "--out", str(tmp_path / "o")], transport=elsewhere)
    changed = httpx.MockTransport(
        lambda request: httpx.Response(200, json=SERVED | {"commit": "abc123-changed"})
    )
    with pytest.raises(SystemExit, match="Serve it from this checkout"):
        mfa.main(["--fixtures", str(fixtures), "--out", str(tmp_path / "o")], transport=changed)
    other_model = httpx.MockTransport(
        lambda request: httpx.Response(200, json=SERVED | {"chat_model": "qwen3:4b"})
    )
    with pytest.raises(SystemExit, match="serves qwen3:4b"):
        mfa.main(["--fixtures", str(fixtures), "--out", str(tmp_path / "o")], transport=other_model)

    def off_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/health":
            return httpx.Response(200, json=SERVED)
        return httpx.Response(200, json={"available": False})

    off = httpx.MockTransport(off_handler)
    with pytest.raises(SystemExit, match="not available"):
        mfa.main(["--fixtures", str(fixtures), "--out", str(tmp_path / "o")], transport=off)
    with pytest.raises(SystemExit, match="no WAV file"):
        mfa.fixtures(tmp_path)


def test_make_fixtures_speaks_each_question_once_and_never_writes_over(tmp_path: Path) -> None:
    class Speaker:
        def speak(self, text: str) -> bytes:
            return b"RIFF" + text.encode()

    mfa.make_fixtures(tmp_path / "f", Speaker())
    found = mfa.fixtures(tmp_path / "f")
    assert [text for _, _, text in found] == mfa.QUESTIONS
    with pytest.raises(SystemExit, match="not written over"):
        mfa.make_fixtures(tmp_path / "f", Speaker())


# The load test, with Locust stood in for: importing Locust patches networking.


class Response:
    def __init__(self, lines: list[bytes], status: int = 200) -> None:
        self.lines, self.status_code = lines, status
        self.request_meta: dict[str, Any] = {}
        self.failed: str | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def iter_lines(self) -> Iterator[bytes]:
        return iter(self.lines)

    def failure(self, message: str) -> None:
        self.failed = message


@pytest.fixture
def locustfile(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    fake = types.ModuleType("locust")
    fake.HttpUser = object  # type: ignore[attr-defined]
    fake.between = lambda low, high: None  # type: ignore[attr-defined]
    fake.task = lambda function: function  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "locust", fake)
    path = Path(__file__).parent.parent / "loadtest" / "locustfile.py"
    spec = importlib.util.spec_from_file_location("locustfile_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ask(module: types.ModuleType, lines: list[bytes]) -> tuple[Response, list[dict[str, Any]]]:
    """Asks once with a clock that moves one second each time it is read."""
    ticks = iter(range(1000))
    module.time = types.SimpleNamespace(perf_counter=lambda: float(next(ticks)))
    response = Response(lines)
    fired: list[dict[str, Any]] = []
    customer = module.Customer()
    customer.on_start()
    customer.new_chat = lambda: "s1"
    customer.client = types.SimpleNamespace(post=lambda *a, **k: response)
    customer.environment = types.SimpleNamespace(
        events=types.SimpleNamespace(
            request=types.SimpleNamespace(fire=lambda **k: fired.append(k))
        )
    )
    customer.ask()
    return response, fired


def test_load_test_times_the_reply_that_stays(locustfile: types.ModuleType) -> None:
    lines = [b"event: status", b"event: token", b"event: reset", b"event: token", b"event: done"]
    response, fired = ask(locustfile, lines)
    assert response.failed is None and "response_time" in response.request_meta
    assert [event["name"] for event in fired] == ["reply shown"]
    # Read at sending (0), the first token (1, withdrawn), the second token (2), the end (3):
    # the time kept is the token that stays.
    assert fired[0]["response_time"] == 2000.0
    assert response.request_meta["response_time"] == 3000.0


def test_load_test_asks_each_question_in_a_new_chat_in_a_seeded_order(
    locustfile: types.ModuleType,
) -> None:
    opened: list[str] = []
    asked: list[str] = []

    def customer() -> Any:
        one = locustfile.Customer()
        one.on_start()
        one.new_chat = lambda: opened.append("chat") or f"s{len(opened)}"
        one.client = types.SimpleNamespace(
            post=lambda path, json, **k: asked.append(json["text"]) or Response([b"event: done"])
        )
        one.environment = types.SimpleNamespace(
            events=types.SimpleNamespace(request=types.SimpleNamespace(fire=lambda **k: None))
        )
        return one

    locustfile.started = locustfile.itertools.count()
    first = customer()
    for _ in range(3):
        first.ask()
    assert len(opened) == 3 and first.session == "s3"
    again: list[str] = list(asked)
    asked.clear()
    locustfile.started = locustfile.itertools.count()
    second = customer()
    for _ in range(3):
        second.ask()
    assert asked == again
    assert "Is there an outage in Leeds?" in locustfile.QUESTIONS
    assert not any(re.search(r"[A-Z]{1,2}\d", q) for q in locustfile.QUESTIONS)


def test_load_test_fails_a_stream_that_ends_in_error(locustfile: types.ModuleType) -> None:
    response, fired = ask(locustfile, [b"event: token", b"event: error"])
    assert response.failed == "The stream ended with error." and fired == []
    response, fired = ask(locustfile, [b"event: reset"])
    assert response.failed == "The stream ended with no closing event." and fired == []


def test_a_transcript_that_differs_only_in_case_and_punctuation_is_not_counted() -> None:
    rows = [
        {
            "said": "How much is Mobile Plus a month?",
            "transcript": "how much is mobile plus a month",
        },
        {
            "said": "How much is Mobile Plus a month?",
            "transcript": "How much is mobile plan a month?",
        },
    ]
    for number, row in enumerate(rows):
        row.update(fixture=f"q0{number}", repeat=0, warm_up=False)
    summary = mfa.summarise(rows, {"script_commit": "a", "server_commit": "a"})
    assert summary["transcript_differs"] == 1
