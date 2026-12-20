"""The app's routes, over a scratch PostgreSQL database and a stand-in model and API.

Needs `CHIHOZHWA_TEST_DATABASE_URL` (a role that may create databases); skipped without it.
Each run makes its own database, migrated to the head, and drops it afterwards.
"""

import asyncio
import datetime as dt
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
import sqlalchemy as sa
from argon2 import PasswordHasher
from fastapi.testclient import TestClient
from test_conversation import TEAMS, TODAY, Search, World, model

from chihozhwagroup import config, db, server, voice
from chihozhwagroup.appstore import Store
from chihozhwagroup.conversation import GREETING, Assistant
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.server import COOKIE, VOICE_THREADS, create_app, voice_status_of

PASSWORD = "a long test password"


@pytest.fixture(scope="module")
def engine() -> Iterator[sa.Engine]:
    if not config.Settings().test_database_url:
        pytest.skip("CHIHOZHWA_TEST_DATABASE_URL is not set")
    base = config.database_url(test=True)
    url = db.create_database(db.with_database(base, "postgres"), db.scratch_name())
    try:
        db.migrate(url)
        made = db.make_engine(url, schema="app")
        yield made
        made.dispose()
    finally:
        db.drop_database(url)


@pytest.fixture
def store(engine: sa.Engine) -> Store:
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "truncate app.admins, app.admin_sessions, app.chat_sessions, app.turns, app.steps, "
            "app.pending_confirmations cascade"
        )
    made = Store(engine)
    made.add_admin("Admin@Example.com", PasswordHasher().hash(PASSWORD))
    return made


def app_with(
    store: Store, decisions: list, seen: list | None = None, world=None, speech=None
) -> TestClient:
    client = OllamaClient(
        "qwen3:8b", num_ctx=12288, transport=model(decisions, [] if seen is None else seen)
    )
    assistant = Assistant(client, world or World(), Search(), TEAMS, TODAY)
    app = create_app(store, assistant, world=store.engine, speech=speech)
    return TestClient(app, base_url="http://127.0.0.1")


class Speech:
    """Stands in for `voice.Voice`: it answers with what it was made with, or raises it."""

    def __init__(self, heard=None, spoken=b"RIFF a wav", listens=True, speaks=True) -> None:
        self.heard = heard or {"text": "Is there an outage?", "seconds": 1.23, "audio_seconds": 2}
        self.spoken, self.listens, self.speaks = spoken, listens, speaks
        self.recordings: list[tuple[bytes, str]] = []
        self.texts: list[str] = []
        # No speech engine kept running unless a test gives one.
        self.server = None
        self.warmed = 0
        self.closed = 0

    def warm(self) -> bool:
        self.warmed += 1
        return True

    def close(self) -> None:
        self.closed += 1

    def availability(self) -> dict:
        return {"speech_to_text": self.listens, "text_to_speech": self.speaks, "missing": []}

    def transcribe(self, audio: bytes, content_type: str) -> dict:
        self.recordings.append((audio, content_type))
        if isinstance(self.heard, Exception):
            raise self.heard
        return self.heard

    def speak(self, text: str) -> bytes:
        self.texts.append(text)
        if isinstance(self.spoken, Exception):
            raise self.spoken
        return self.spoken


def events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def sign_in(client: TestClient) -> None:
    response = client.post(
        "/api/admin/login", json={"email": "admin@example.com", "password": PASSWORD}
    )
    assert response.status_code == 200
    assert COOKIE in response.cookies


def test_a_chat_streams_its_reply_and_is_recorded(store: Store):
    seen: list[dict] = []
    client = app_with(
        store,
        [
            {"action": "search", "text": "", "query": "mobile plus"},
            {"action": "reply", "text": "Mobile Plus is £20.00 a month."},
        ],
        seen,
    )
    opened = client.post("/api/chat/sessions").json()
    assert opened["greeting"] == GREETING
    session = opened["session_id"]
    response = client.post(f"/api/chat/sessions/{session}/messages", json={"text": "Price?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    got = events(response.text)
    kinds = [event for event, _ in got]
    assert kinds[0] == "status" and kinds[-1] == "done"
    assert "".join(data["text"] for event, data in got if event == "token") == (
        "Mobile Plus is £20.00 a month."
    )
    done = got[-1][1]
    assert done["reply"] == "Mobile Plus is £20.00 a month."
    assert done["action"] == "reply" and done["verified"] is False and done["pending"] == []
    read = client.get(f"/api/chat/sessions/{session}").json()
    assert [message["role"] for message in read["messages"]] == ["agent", "customer", "agent"]
    assert read["messages"][0]["text"] == GREETING

    # The admin sees the turn, each step, and the request exactly as sent.
    assert client.get("/api/admin/conversations").status_code == 401
    sign_in(client)
    listed = client.get("/api/admin/conversations").json()
    assert listed["total"] == 1
    assert listed["items"][0]["first_message"] == "Price?"
    detail = client.get(f"/api/admin/conversations/{session}").json()
    (turn,) = detail["turns"]
    assert turn["decision"] == "replied_after_search"
    assert [step["kind"] for step in turn["steps"]] == ["model", "search", "model"]
    model_requests = [body for body in seen if "format" in body]
    assert turn["steps"][0]["request"] == model_requests[0]
    (document,) = turn["steps"][1]["response"]["documents"]
    assert document["rank"] == 1 and document["path"] == "plans/mobile-plus-ab12cd.md"
    assert document["title"] == "Mobile Plus costs £20.00 a month."
    assert listed["items"][0]["decision"] == "replied_after_search"
    assert turn["timings"]["turn_ms"] >= 0
    stats = client.get("/api/admin/stats").json()
    assert stats["conversations"] == 1 and stats["turns"] == 1
    assert stats["decisions"] == {"replied_after_search": 1}
    assert client.get("/api/admin/conversations", params={"q": "price"}).json()["total"] == 1
    assert client.get("/api/admin/conversations", params={"q": "nothing"}).json()["total"] == 0
    assert (
        client.get("/api/admin/conversations", params={"decision": "declined"}).json()["total"] == 0
    )


def test_a_change_waits_for_the_customer_and_the_decision_is_recorded(store: Store):
    world = World()
    client = app_with(
        store,
        [
            {"action": "verify_identity"},
            {"action": "tool", "text": "", "tool": "set_roaming", "arguments": {"line_id": "L1"}},
            {"action": "reply", "text": "Please confirm with the button."},
        ],
        world=world,
    )
    session = client.post("/api/chat/sessions").json()["session_id"]

    def send(text: str) -> dict:
        url = f"/api/chat/sessions/{session}/messages"
        return events(client.post(url, json={"text": text}).text)[-1][1]

    # The identity check asks one detail at a time.
    assert send("roaming on please")["reply"].endswith("What's your full name?")
    assert send("Ada Moyo")["reply"] == "Thanks. What's your date of birth?"
    assert send("not sure")["reply"] == "And what's the postcode on your account?"
    assert send("XA1 1AA")["reply"] == "No problem. What's a phone number on your account?"
    done = send("07700 900001")
    assert done["verified"] is True
    assert done["pending"] == [
        {"confirmation_id": "CONF-1", "summary": "Switch roaming on for 07700 900001."}
    ]
    assert client.get(f"/api/chat/sessions/{session}").json()["pending"] == done["pending"]
    decided = client.post(
        f"/api/chat/sessions/{session}/confirmations/CONF-1", json={"approve": True}
    )
    assert decided.status_code == 200
    assert decided.json()["status"] == "completed"
    again = client.post(
        f"/api/chat/sessions/{session}/confirmations/CONF-1", json={"approve": True}
    )
    assert again.status_code == 409
    assert again.json()["status"] == "already_decided"
    assert again.json()["decided"] == "completed"
    assert client.get(f"/api/chat/sessions/{session}").json()["pending"] == []
    sign_in(client)
    detail = client.get(f"/api/admin/conversations/{session}").json()
    assert detail["customer"] == {"id": "C000001", "name": "Ada Moyo"} and detail["verified"]
    assert [turn["kind"] for turn in detail["turns"]] == ["customer"] * 5 + ["confirmation"]
    assert detail["turns"][0]["decision"] == "asked_for_identity"
    assert detail["turns"][-1]["decision"] == "change_completed"
    assert detail["confirmations"][0]["decided"] == "completed"


def test_a_chat_is_read_back_from_the_database_after_a_restart(store: Store):
    client = app_with(store, [{"action": "reply", "text": "Hello."}])
    session = client.post("/api/chat/sessions").json()["session_id"]
    client.post(f"/api/chat/sessions/{session}/messages", json={"text": "Hi"})
    seen: list[dict] = []
    later = app_with(store, [{"action": "reply", "text": "Still here."}], seen)
    got = events(later.post(f"/api/chat/sessions/{session}/messages", json={"text": "And?"}).text)
    assert got[-1][1]["reply"] == "Still here."
    contents = [message["content"] for message in seen[0]["messages"]]
    assert "Hi" in contents and "And?" in contents


def test_unknown_sessions_bad_input_and_other_hosts_are_refused(store: Store):
    client = app_with(store, [])
    assert client.post("/api/chat/sessions/nope/messages", json={"text": "x"}).status_code == 404
    assert client.get("/api/chat/sessions/nope").status_code == 404
    session = client.post("/api/chat/sessions").json()["session_id"]
    too_long = client.post(f"/api/chat/sessions/{session}/messages", json={"text": "x" * 2001})
    assert too_long.status_code == 422
    other = TestClient(client.app, base_url="http://attacker.example")
    assert other.get("/api/health").status_code == 400


def test_admin_login_logout_and_wrong_passwords(store: Store):
    client = app_with(store, [])
    wrong = client.post("/api/admin/login", json={"email": "admin@example.com", "password": "x"})
    assert wrong.status_code == 401
    unknown = client.post("/api/admin/login", json={"email": "who@example.com", "password": "x"})
    assert unknown.status_code == 401
    sign_in(client)
    assert client.get("/api/admin/me").json()["email"] == "admin@example.com"
    cookie = client.cookies.get(COOKIE)
    # Only the token's hash is kept.
    with store.engine.connect() as connection:
        kept = connection.exec_driver_sql("select token_hash from app.admin_sessions").scalars()
        assert cookie not in list(kept)
    assert client.post("/api/admin/logout").status_code == 200
    client.cookies.set(COOKIE, cookie)
    assert client.get("/api/admin/me").status_code == 401


def test_login_is_throttled_after_repeated_failures(store: Store):
    client = app_with(store, [])
    for _ in range(10):
        client.post("/api/admin/login", json={"email": "admin@example.com", "password": "no"})
    blocked = client.post(
        "/api/admin/login", json={"email": "admin@example.com", "password": PASSWORD}
    )
    assert blocked.status_code == 429


def test_admin_sees_the_mock_customers(store: Store):
    with store.engine.begin() as connection:
        connection.execute(sa.delete(db.mobile_lines))
        connection.execute(sa.delete(db.bills))
        connection.execute(sa.delete(db.broadband_services))
        connection.execute(sa.delete(db.customers))
        connection.execute(
            sa.insert(db.customers).values(
                customer_id="C000001",
                full_name="Ada Moyo",
                date_of_birth=dt.date(1980, 2, 3),
                email="ada@example.com",
                town_id="town-1",
                billing_postcode="XA1 1AA",
                joined_on=dt.date(2020, 1, 1),
                bill_day=1,
                pays_by="card",
                paper_bill=False,
                vulnerable=False,
                marketing_opt_in=False,
            )
        )
    client = app_with(store, [])
    sign_in(client)
    listed = client.get("/api/admin/customers", params={"q": "moyo"}).json()
    assert listed["total"] == 1
    assert listed["items"] == [
        {
            "id": "C000001",
            "full_name": "Ada Moyo",
            "date_of_birth": "1980-02-03",
            "postcode": "XA1 1AA",
            "phone": None,
            "plan": None,
            "email": "ada@example.com",
        }
    ]
    one = client.get("/api/admin/customers/C000001").json()
    assert one["date_of_birth"] == "1980-02-03" and one["address"] == "1, XA1 1AA"
    assert one["lines"] == [] and one["broadband"] == [] and one["recent_bills"] == []
    assert client.get("/api/admin/customers/C999999").status_code == 404


def test_a_message_holding_nul_is_refused(store: Store):
    client = app_with(store, [])
    session = client.post("/api/chat/sessions").json()["session_id"]
    refused = client.post(f"/api/chat/sessions/{session}/messages", json={"text": "a\x00b"})
    assert refused.status_code == 422


def test_text_that_cannot_be_encoded_is_refused_and_never_written_back(store: Store):
    """Half of a surrogate pair arrives as a JSON escape. Neither the database nor a JSON
    answer can hold it, so the refusal says where and why and not what was sent."""
    client = app_with(store, [])
    session = client.post("/api/chat/sessions").json()["session_id"]
    json_body = {"Content-Type": "application/json"}
    message = client.post(
        f"/api/chat/sessions/{session}/messages",
        content=rb'{"text": "hello \ud83d there"}',
        headers=json_body,
    )
    login = client.post(
        "/api/admin/login",
        content=rb'{"email": "a\ud83d@example.com", "password": "x\ud83d"}',
        headers=json_body,
    )
    too_long = client.post(
        f"/api/chat/sessions/{session}/messages",
        content=b'{"text": "' + b"\\ud83d" * 2001 + b'"}',
        headers=json_body,
    )
    nul = client.post("/api/admin/login", json={"email": "a\x00b@example.com", "password": "x"})
    for refused in (message, login, too_long, nul):
        assert refused.status_code == 422
        assert refused.json()["error"] == "invalid_request"
    assert message.json()["message"].startswith("text: ")
    assert "email" in login.json()["message"] and "password" in login.json()["message"]
    assert "NUL" in nul.json()["message"]


def test_a_turn_that_cannot_be_saved_is_taken_back_in_memory_and_not_logged(
    store: Store, capsys: pytest.CaptureFixture[str]
):
    class FailsOnce(Store):
        failed = False

        def record_turn(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise ValueError("the customer wrote: my secret words")
            return super().record_turn(*args, **kwargs)

    failing = FailsOnce(store.engine)
    seen: list[dict] = []
    client = app_with(
        failing,
        [
            {"action": "reply", "text": "First."},
            {"action": "reply", "text": "Second."},
        ],
        seen,
    )
    session = client.post("/api/chat/sessions").json()["session_id"]
    url = f"/api/chat/sessions/{session}/messages"
    got = events(client.post(url, json={"text": "my secret words"}).text)
    assert got[-1][0] == "error"
    printed = capsys.readouterr().out
    assert "ValueError" in printed and "secret" not in printed
    # Nothing of the failed turn is kept: the next request to the model does not hold it.
    got = events(client.post(url, json={"text": "Hello again"}).text)
    assert got[-1][1]["reply"] == "Second."
    contents = [message["content"] for message in seen[-1]["messages"]]
    assert "Hello again" in contents and "my secret words" not in contents
    assert "First." not in " ".join(contents)
    assert [m["text"] for m in client.get(f"/api/chat/sessions/{session}").json()["messages"]][
        1:
    ] == ["Hello again", "Second."]


def test_login_is_throttled_by_email_not_by_address(store: Store):
    client = app_with(store, [])
    for _ in range(10):
        client.post("/api/admin/login", json={"email": "admin@example.com", "password": "no"})
    # Behind the proxy every client has one address: another email from it is not refused.
    other_here = client.post("/api/admin/login", json={"email": "who@example.com", "password": "x"})
    assert other_here.status_code == 401
    # From another address the same email is still refused, and another email is not.
    elsewhere = TestClient(client.app, base_url="http://127.0.0.1", client=("10.0.0.2", 1))
    blocked = elsewhere.post(
        "/api/admin/login", json={"email": "ADMIN@example.com", "password": PASSWORD}
    )
    assert blocked.status_code == 429
    other = elsewhere.post("/api/admin/login", json={"email": "who@example.com", "password": "x"})
    assert other.status_code == 401


def test_a_chat_whose_turn_is_running_is_never_dropped(store: Store, monkeypatch):
    from chihozhwagroup import server

    monkeypatch.setattr(server, "MAX_CHATS", 2)
    client = OllamaClient("qwen3:8b", num_ctx=12288, transport=model([], []))
    chats = server.Chats(store, Assistant(client, World(), Search(), TEAMS, TODAY))
    busy = chats.assistant.new_chat()
    chats.add("busy", busy)
    busy.lock.acquire()
    try:
        for name in ("a", "b", "c"):
            chats.add(name, chats.assistant.new_chat())
        assert "busy" in chats.held and len(chats.held) == 2
        # A copy read back meanwhile would be a second chat: hold says to use the held one.
        assert chats.hold("busy", busy) is True
        assert chats.hold("busy", chats.assistant.new_chat()) is False
    finally:
        busy.lock.release()
    # Once its lock is free it is dropped in its turn, least recently used first.
    for name in ("d", "e"):
        chats.add(name, chats.assistant.new_chat())
    assert "busy" not in chats.held


def test_a_change_can_be_confirmed_after_a_restart_through_the_real_api():
    """The chat is read back from the database with no API session; the change it asked
    for is decided through a new session of the same customer."""
    import httpx
    from pg import FACTS, requires_postgres, seeded_world

    from chihozhwagroup import api
    from chihozhwagroup.conversation import HttpWorld
    from chihozhwagroup.facts import load_all, today_of

    if requires_postgres.args[0]:
        pytest.skip(requires_postgres.kwargs["reason"])
    url = seeded_world(customers=200, seed=11)
    try:
        world = db.make_engine(url)
        with world.connect() as connection:
            row = connection.execute(
                sa.select(db.customers, db.mobile_lines.c.line_id)
                .join(db.mobile_lines, db.mobile_lines.c.customer_id == db.customers.c.customer_id)
                .where(db.mobile_lines.c.status == "active")
                .where(sa.not_(db.mobile_lines.c.roaming_enabled))
                .order_by(db.customers.c.customer_id)
            ).first()
            assert row is not None
            shared = connection.execute(
                sa.select(sa.func.count())
                .select_from(db.customers)
                .where(db.customers.c.full_name == row.full_name)
            ).scalar_one()
        if shared != 1:
            pytest.skip("The first such customer's name is shared in this world.")
        name = " ".join(word for word in row.full_name.split() if not word.endswith("."))
        areas = load_all(FACTS)
        decisions = iter(
            [
                {"action": "verify_identity"},
                {
                    "action": "tool",
                    "tool": "set_roaming",
                    "arguments": {"line_id": row.line_id, "enabled": True},
                },
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            properties = body.get("format", {}).get("properties", {})
            if "full_name" in properties:
                answer: dict = {"full_name": name}
                if "kind" in properties:
                    answer["kind"] = "detail"
            elif "format" in body:
                answer = next(decisions)
            else:
                answer = {}
            done = {
                "message": {"role": "assistant", "content": json.dumps(answer)},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            }
            return httpx.Response(200, content=json.dumps(done).encode())

        def started(key: str) -> TestClient:
            """The app as a fresh process makes it: its own harness key and API."""
            world_api = HttpWorld(TestClient(api.create_app(url, FACTS, key)), key)
            client = OllamaClient("qwen3:8b", num_ctx=12288, transport=httpx.MockTransport(handler))
            assistant = Assistant(client, world_api, Search(), api.teams_of(areas), today_of(areas))
            store = Store(db.make_engine(url, schema="app"))
            return TestClient(create_app(store, assistant), base_url="http://127.0.0.1")

        first = started("key-before")
        session = first.post("/api/chat/sessions").json()["session_id"]

        def send(app: TestClient, text: str) -> dict:
            got = events(
                app.post(f"/api/chat/sessions/{session}/messages", json={"text": text}).text
            )
            return got[-1][1]

        send(first, "switch roaming on please")
        send(first, name)
        send(first, str(row.date_of_birth))
        done = send(first, row.billing_postcode)
        assert done["verified"] is True and len(done["pending"]) == 1
        confirmation_id = done["pending"][0]["confirmation_id"]

        later = started("key-after")
        decided = later.post(
            f"/api/chat/sessions/{session}/confirmations/{confirmation_id}",
            json={"approve": True},
        )
        assert decided.status_code == 200, decided.text
        assert decided.json()["status"] == "completed"
        with world.connect() as connection:
            enabled = connection.execute(
                sa.select(db.mobile_lines.c.roaming_enabled).where(
                    db.mobile_lines.c.line_id == row.line_id
                )
            ).scalar_one()
        assert enabled is True
        world.dispose()
    finally:
        db.drop_database(url)


def test_a_confirmation_not_saved_keeps_nothing_and_the_change_still_waits(
    store: Store, monkeypatch
):
    client = app_with(
        store,
        [
            {"action": "verify_identity"},
            {"action": "tool", "text": "", "tool": "set_roaming", "arguments": {"line_id": "L1"}},
            {"action": "reply", "text": "Please confirm with the button."},
        ],
    )
    session = client.post("/api/chat/sessions").json()["session_id"]
    for text in ("roaming on please", "Ada Moyo", "not sure", "XA1 1AA", "07700 900001"):
        client.post(f"/api/chat/sessions/{session}/messages", json={"text": text})
    turns_before = len(client.get(f"/api/chat/sessions/{session}").json()["messages"])

    def fails(*args, **kwargs):
        raise RuntimeError("database gone")

    monkeypatch.setattr(store, "record_turn", fails)
    failed = client.post(
        f"/api/chat/sessions/{session}/confirmations/CONF-1", json={"approve": True}
    )
    assert failed.status_code == 500 and failed.json()["error"] == "not_saved"
    monkeypatch.undo()
    # Neither the decision nor the turn was kept: the change is still waiting in the app.
    after = client.get(f"/api/chat/sessions/{session}").json()
    assert len(after["messages"]) == turns_before
    assert [p["confirmation_id"] for p in after["pending"]] == ["CONF-1"]


VOICE_LIMITS = {"max_audio_seconds": 30, "max_speak_characters": 600}
WEBM = {"Content-Type": "audio/webm;codecs=opus"}


def test_the_voice_route_says_what_can_work_and_never_fails(store: Store):
    def asked(speech) -> dict:
        response = app_with(store, [], speech=speech).get("/api/voice")
        assert response.status_code == 200
        return response.json()

    off = {"available": False, "speech_to_text": False, "text_to_speech": False, **VOICE_LIMITS}
    assert asked(None) == off
    assert asked(Speech()) == {
        "available": True,
        "speech_to_text": True,
        "text_to_speech": True,
        **VOICE_LIMITS,
    }
    # Voice is available only when it can both listen and speak; each is also said apart.
    assert asked(Speech(speaks=False)) == off | {"speech_to_text": True}
    assert asked(Speech(listens=False)) == off | {"text_to_speech": True}

    class Broken(Speech):
        def availability(self) -> dict:
            raise OSError("the drive has gone")

    assert asked(Broken()) == off


def test_a_recording_comes_back_as_text_and_nothing_is_sent_to_the_agent_or_kept(store: Store):
    seen: list[dict] = []
    speech = Speech()
    client = app_with(store, [], seen, speech=speech)
    session = client.post("/api/chat/sessions").json()["session_id"]
    response = client.post(
        f"/api/chat/sessions/{session}/voice/transcribe",
        content=b"\x1aE\xdf\xa3 opus",
        headers=WEBM,
    )
    assert response.status_code == 200
    assert response.json() == {"text": "Is there an outage?", "seconds": 1.23}
    assert speech.recordings == [(b"\x1aE\xdf\xa3 opus", "audio/webm;codecs=opus")]
    # The transcript is the web app's to show and send: no turn was made of it.
    assert [body for body in seen if "format" in body] == []
    read = client.get(f"/api/chat/sessions/{session}").json()
    assert [message["role"] for message in read["messages"]] == ["agent"]
    sign_in(client)
    assert client.get(f"/api/admin/conversations/{session}").json()["turns"] == []
    # Silence is an answer too.
    quiet = Speech(heard={"text": "", "seconds": 0.05, "audio_seconds": 1.0})
    client = app_with(store, [], speech=quiet)
    silent = client.post(
        f"/api/chat/sessions/{session}/voice/transcribe", content=b"OggS", headers=WEBM
    )
    assert silent.status_code == 200 and silent.json() == {"text": "", "seconds": 0.05}


def test_a_recording_that_cannot_be_transcribed_is_refused_in_the_apps_shape(
    store: Store, capsys: pytest.CaptureFixture[str]
):
    def sent(speech, content: bytes = b"OggS", session: str | None = None, headers=WEBM):
        client = app_with(store, [], speech=speech)
        session = session or client.post("/api/chat/sessions").json()["session_id"]
        url = f"/api/chat/sessions/{session}/voice/transcribe"
        response = client.post(url, content=content, headers=headers)
        assert set(response.json()) == {"error", "message"}
        return response.status_code, response.json()["error"]

    # An unknown session is answered as the message route answers it, before anything else.
    assert sent(Speech(), session="nope") == (404, "session_not_found")
    assert sent(None, session="nope") == (404, "session_not_found")
    # Voice that is not set up, in whole or for listening alone.
    assert sent(None) == (503, "voice_not_set_up")
    assert sent(Speech(listens=False)) == (503, "voice_not_set_up")
    assert sent(Speech(heard=voice.NotSetUp("voice_not_set_up", "Gone."))) == (
        503,
        "voice_not_set_up",
    )
    # A recording over the limit is not handed on at all.
    large = Speech()
    assert sent(large, content=b"x" * (voice.MAX_AUDIO_BYTES + 1)) == (413, "audio_too_large")
    assert large.recordings == []
    at_limit = app_with(store, [], speech=large)
    session = at_limit.post("/api/chat/sessions").json()["session_id"]
    url = f"/api/chat/sessions/{session}/voice/transcribe"
    whole = at_limit.post(url, content=b"x" * voice.MAX_AUDIO_BYTES, headers=WEBM)
    assert whole.status_code == 200 and len(large.recordings) == 1
    assert sent(Speech(heard=voice.TooLarge("audio_too_long", "Too long."))) == (
        413,
        "audio_too_long",
    )
    # What is not sound, or cannot be read. The stand-in is told the type as it was sent.
    not_audio = Speech(heard=voice.Unreadable("not_audio", "Send a sound recording."))
    assert sent(not_audio, headers={"Content-Type": "text/plain"}) == (422, "not_audio")
    assert not_audio.recordings == [(b"OggS", "text/plain")]
    assert sent(Speech(heard=voice.Unreadable("audio_unreadable", "No."))) == (
        422,
        "audio_unreadable",
    )
    # A tool that failed, and an error nobody expected: its type is printed, not its text.
    assert sent(Speech(heard=voice.Failed("voice_failed", "No."))) == (500, "voice_failed")
    assert capsys.readouterr().out == ""
    assert sent(Speech(heard=ValueError("the customer said: my secret words"))) == (
        500,
        "voice_failed",
    )
    printed = capsys.readouterr().out
    assert "ValueError" in printed and "secret" not in printed
    # A voice error of no kind, or of a kind with no status of its own, is still answered
    # in the app's shape, with the status of the nearest kind that has one.
    assert sent(Speech(heard=voice.VoiceError("voice_failed", "No."))) == (500, "voice_failed")

    class Truncated(voice.TooLarge):
        pass

    assert sent(Speech(heard=Truncated("audio_too_long", "Too long."))) == (413, "audio_too_long")
    assert voice_status_of(voice.VoiceError("x", "y")) == 500
    assert voice_status_of(Truncated("x", "y")) == 413


def test_the_real_checks_on_a_recording_reach_the_route(store: Store, tmp_path, monkeypatch):
    """The routes over a real `Voice` whose tools are there in name and never run."""
    for name in ("model.bin", "voice.onnx", "voice.onnx.json"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setattr(voice, "on_path", lambda tool: True)
    monkeypatch.setattr(voice, "installed", lambda package: True)
    speech = voice.Voice(
        tmp_path / "model.bin", tmp_path / "voice.onnx", run=lambda *a, **k: pytest.fail("ran")
    )
    client = app_with(store, [], speech=speech)
    assert client.get("/api/voice").json()["available"] is True
    session = client.post("/api/chat/sessions").json()["session_id"]
    url = f"/api/chat/sessions/{session}/voice/transcribe"
    cases = [
        (b"OggS....", {"Content-Type": "application/json"}, 422, "not_audio"),
        (b"OggS....", {}, 422, "not_audio"),
        (b"not a recording", WEBM, 422, "audio_unreadable"),
        (b"", WEBM, 422, "audio_unreadable"),
        (b"x" * (voice.MAX_AUDIO_BYTES + 1), WEBM, 413, "audio_too_large"),
    ]
    for content, headers, status, code in cases:
        response = client.post(url, content=content, headers=headers)
        assert (response.status_code, response.json()["error"]) == (status, code)
    spoken = client.post(f"/api/chat/sessions/{session}/voice/speak", json={"text": " \n "})
    assert (spoken.status_code, spoken.json()["error"]) == (422, "no_text")
    # With a model file gone the same app says so, and the routes answer 503.
    (tmp_path / "model.bin").unlink()
    assert client.get("/api/voice").json() == {
        "available": False,
        "speech_to_text": False,
        "text_to_speech": True,
        **VOICE_LIMITS,
    }
    assert client.post(url, content=b"OggS....", headers=WEBM).status_code == 503


def test_a_text_is_spoken_as_a_wav_and_what_cannot_be_spoken_is_refused(store: Store):
    speech = Speech(spoken=b"RIFF....WAVEfmt ")
    client = app_with(store, [], speech=speech)
    session = client.post("/api/chat/sessions").json()["session_id"]
    url = f"/api/chat/sessions/{session}/voice/speak"
    response = client.post(url, json={"text": "Your bill is £20.00."})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["cache-control"] == "no-store"
    assert response.content == b"RIFF....WAVEfmt " and speech.texts == ["Your bill is £20.00."]
    assert client.post(url, json={"text": "a" * 600}).status_code == 200

    def refused(response) -> tuple[int, str]:
        assert set(response.json()) == {"error", "message"}
        return response.status_code, response.json()["error"]

    # Too long, empty or not there: refused as any other body that does not fit.
    for body in ({"text": "a" * 601}, {"text": ""}, {}):
        assert refused(client.post(url, json=body)) == (422, "invalid_request")
    assert len(speech.texts) == 2
    assert refused(client.post("/api/chat/sessions/nope/voice/speak", json={"text": "Hi"})) == (
        404,
        "session_not_found",
    )
    for off in (None, Speech(speaks=False)):
        assert refused(app_with(store, [], speech=off).post(url, json={"text": "Hi"})) == (
            503,
            "voice_not_set_up",
        )
    failing = Speech(spoken=voice.Failed("voice_failed", "The text could not be spoken."))
    assert refused(app_with(store, [], speech=failing).post(url, json={"text": "Hi"})) == (
        500,
        "voice_failed",
    )
    # No turn is made of a text that was spoken.
    assert [m["role"] for m in client.get(f"/api/chat/sessions/{session}").json()["messages"]] == [
        "agent"
    ]


def test_the_voice_routes_answer_only_this_machine_by_name(store: Store):
    client = app_with(store, [], speech=Speech())
    other = TestClient(client.app, base_url="http://attacker.example")
    assert other.get("/api/voice").status_code == 400
    assert other.post("/api/chat/sessions/x/voice/speak", json={"text": "Hi"}).status_code == 400


def test_the_chat_still_answers_while_voice_requests_wait(store: Store):
    """Voice requests held up do not hold the threads the chat's own work runs on."""
    go, inside = threading.Event(), threading.Semaphore(0)

    class Slow(Speech):
        def transcribe(self, audio: bytes, content_type: str) -> dict:
            inside.release()
            go.wait(10)
            return super().transcribe(audio, content_type)

    async def few_threads() -> None:
        # Fewer threads for the chat's work than voice requests that wait, so that voice
        # held on those threads would leave the chat none.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))

    answers: list[tuple[int, str]] = []
    with app_with(store, [{"action": "reply", "text": "Hello."}], speech=Slow()) as client:
        client.portal.call(few_threads)
        session = client.post("/api/chat/sessions").json()["session_id"]
        url = f"/api/chat/sessions/{session}/voice/transcribe"

        def record() -> None:
            response = client.post(url, content=b"OggS", headers=WEBM)
            answers.append((response.status_code, response.json().get("error", "")))

        def chat() -> None:
            response = client.post(f"/api/chat/sessions/{session}/messages", json={"text": "Hi"})
            answers.append((response.status_code, events(response.text)[-1][0]))

        recordings = [threading.Thread(target=record) for _ in range(VOICE_THREADS + 2)]
        try:
            for thread in recordings:
                thread.start()
            for _ in range(VOICE_THREADS):
                assert inside.acquire(timeout=5)
            # Those beyond the voice threads were refused at once, not queued.
            deadline = time.monotonic() + 5
            while len(answers) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert answers == [(429, "voice_busy")] * 2
            talking = threading.Thread(target=chat)
            talking.start()
            talking.join(5)
            assert not talking.is_alive() and answers[-1] == (200, "done")
        finally:
            go.set()
            for thread in recordings:
                thread.join(10)
    assert sorted(answers).count((200, "")) == VOICE_THREADS


class Engine:
    """Stands in for a `voice.WhisperServer`: it only counts."""

    def __init__(self) -> None:
        self.started = threading.Event()

    def start(self) -> None:
        self.started.set()


def test_opening_a_chat_starts_the_speech_engine_without_waiting_for_it(store: Store):
    speech = Speech()
    speech.server = Engine()
    started = threading.Event()
    speech.warm = lambda: (started.wait(5), speech.server.start())  # type: ignore[method-assign]
    client = app_with(store, [], speech=speech)
    # The engine has not started when the chat is answered: nothing waits for it.
    response = client.post("/api/chat/sessions")
    assert response.status_code == 200
    assert not speech.server.started.is_set()
    started.set()
    assert speech.server.started.wait(5)


def test_the_web_app_can_ask_for_the_speech_engine_to_be_started(store: Store):
    speech = Speech()
    speech.server = Engine()
    client = app_with(store, [], speech=speech)
    response = client.post("/api/voice/warm")
    assert response.status_code == 202 and response.json() == {"warming": True}
    deadline = time.monotonic() + 5
    while speech.warmed == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert speech.warmed == 1
    # Nothing to start: no voice, no engine kept, or speech to text not there.
    assert app_with(store, [], speech=None).post("/api/voice/warm").json() == {"warming": False}
    assert app_with(store, [], speech=Speech()).post("/api/voice/warm").json() == {"warming": False}
    deaf = Speech(listens=False)
    deaf.server = Engine()
    assert app_with(store, [], speech=deaf).post("/api/voice/warm").json() == {"warming": False}


def test_the_speech_engine_is_stopped_with_the_app(store: Store):
    speech = Speech()
    client = app_with(store, [], speech=speech)
    with client:
        client.get("/api/voice")
    assert speech.closed == 1


def test_the_whisper_model_can_be_named_in_the_environment(monkeypatch, tmp_path):
    from chihozhwagroup import server

    monkeypatch.setenv("CHIHOZHWA_WHISPER_MODEL", str(tmp_path / "small.bin"))
    assert server.whisper_model_default() == str(tmp_path / "small.bin")
    monkeypatch.setenv("CHIHOZHWA_WHISPER_MODEL", "")
    assert server.whisper_model_default() == "data/models/whisper/ggml-small.bin"


# Models loaded before `serve` takes a request


class _Client:
    model = "qwen3:8b"


class _Assistant:
    def __init__(self, loads: bool) -> None:
        self.client = _Client()
        self.loads = loads
        self.warms: list[float] = []

    def warm(self, every_s: float = 30.0) -> None:
        self.warms.append(every_s)

    def warmed(self) -> bool:
        return self.loads


class _Speech:
    def __init__(self, starts: bool, server: object = object()) -> None:
        self.server = server
        self.starts = starts
        self.warms = 0

    def warm(self) -> bool:
        self.warms += 1
        return self.starts

    def availability(self) -> dict[str, bool]:
        return {"speech_to_text": True}


def test_load_models_loads_the_chat_model_at_once_and_starts_the_speech_engine(capsys):
    assistant, speech = _Assistant(loads=True), _Speech(starts=True)
    server.load_models(assistant, speech)  # type: ignore[arg-type]
    # every_s=0: a warm-up made in the last 30 s does not stand in for this one.
    assert assistant.warms == [0]
    assert speech.warms == 1
    out = capsys.readouterr().out
    assert "Chat model ready in" in out and "Speech engine ready in" in out


def test_load_models_stops_serve_when_the_chat_model_does_not_load():
    speech = _Speech(starts=True)
    with pytest.raises(SystemExit, match="Could not load qwen3:8b"):
        server.load_models(_Assistant(loads=False), speech)  # type: ignore[arg-type]
    assert speech.warms == 0


def test_load_models_goes_on_without_voice_when_the_speech_engine_does_not_start(capsys):
    server.load_models(_Assistant(loads=True), _Speech(starts=False))  # type: ignore[arg-type]
    assert "tried again when a chat opens" in capsys.readouterr().out
    # No speech engine kept: nothing to start.
    speech = _Speech(starts=True, server=None)
    server.load_models(_Assistant(loads=True), speech)  # type: ignore[arg-type]
    assert speech.warms == 0
