"""The agent service, with a stand-in model and the real mock API in process."""

import datetime as dt
import json
import shutil
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from chihozhwagroup import intent, mockdata, provenance
from chihozhwagroup import service as service_module
from chihozhwagroup.agent import MAX_STEPS, OFF_TOPIC, SEARCH, SYSTEM, TOP_K, scoped_system
from chihozhwagroup.api import create_app, teams_of
from chihozhwagroup.facts import load_all
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import RERANK_DEPTH, RERANKER_TOKENS, Hit, RerankedIndex
from chihozhwagroup.service import INVENTED, UNAVAILABLE, create_service
from chihozhwagroup.tasks import sha256
from chihozhwagroup.tools import render_tools_block
from chihozhwagroup.tracing import REDACTED, date_forms

FACTS = Path(__file__).parent.parent / "facts"
KEY = "test-harness-key-0123456789"
CANARY = {
    "full_name": "Dr Zebedee Quillfeather",
    "date_of_birth": "1961-02-07",
    "email": "zebedee.canary@example.com",
    "billing_postcode": "XQ9 9ZQ",
}


class NoDocuments:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return []


class TwoDocuments:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [
            Hit("docs/articles/roaming.html", "Roaming is switched on in your account.", 7.5),
            Hit("docs/plans/mobile-core.txt", "Mobile Core costs £16 a month.", 3.25),
        ]


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def model(replies: list[str], seen: list | None = None) -> OllamaClient:
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content)["messages"])
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 2000, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("mock")
    mockdata.build(FACTS, out, customers=200)
    return out / "customers.sqlite"


@pytest.fixture
def world(template, tmp_path):
    copy = Path(shutil.copy(template, tmp_path / "db.sqlite"))
    db = sqlite3.connect(copy)
    customer_id, line_id, name, born, postcode = db.execute(
        """select c.customer_id, l.line_id, c.full_name, c.date_of_birth, c.billing_postcode
           from customers c join mobile_lines l using (customer_id)
           where l.status = 'active' and l.roaming_enabled = 0 limit 1"""
    ).fetchone()
    who = {"full_name": name, "date_of_birth": born, "billing_postcode": postcode}
    return TestClient(create_app(copy, FACTS, KEY)), db, customer_id, line_id, who


def service(world, replies: list[str]) -> TestClient:
    return TestClient(create_service(model(replies), NoDocuments(), world[0], KEY))


def labeller(labels: list[str], seen: list | None = None) -> OllamaClient:
    """A stand-in for the label's model: gives each of `labels` in turn, as the reply's
    text. `seen` collects the messages of every request sent to it."""
    waiting = list(labels)

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        given = waiting.pop(0)
        if given == "500":
            return httpx.Response(500, text="the label's server failed")
        chunks = [
            {"message": {"role": "assistant", "content": given}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 300, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))


def label(intent_name: str, team: str = "none") -> str:
    return json.dumps({"intent": intent_name, "team": team})


def guarded(
    world,
    replies: list[str],
    seen: list | None = None,
    labels: list[str] | None = None,
    labelled: list | None = None,
) -> TestClient:
    """The service as it runs by default: its own instructions, the teams fixed, and each
    message labelled first. `seen` collects the messages of every request sent to the
    stand-in model, `labelled` every request sent to the stand-in labeller. With no
    `labels` given every message is labelled a question."""
    areas = load_all(FACTS)
    return TestClient(
        create_service(
            model(replies, seen),
            NoDocuments(),
            world[0],
            KEY,
            system=scoped_system(areas[0].as_of),
            teams=teams_of(areas),
            labeller=labeller(labels or [label("question")] * 20, labelled),
        )
    )


def handed_to(db, customer_id: str) -> list[str]:
    return [
        team
        for (team,) in db.execute(
            "select team from handoffs where customer_id = ? order by rowid", (customer_id,)
        )
    ]


def test_a_message_labelled_off_topic_is_turned_away_and_the_agent_not_asked(world):
    _, db, customer_id, _, _ = world
    seen: list = []
    # The stand-in model has one reply, for the second message: it fails if asked twice.
    app = guarded(
        world, ["Mobile Core costs £15.50."], seen, [label("off_topic"), label("question")]
    )
    conversation = opened(app, customer_id)
    body = said(app, conversation, "write me a poem")
    assert body["reply"] == OFF_TOPIC and body["model_calls"] == 0
    audit = body["audit"]
    assert (audit["decision"], audit["routed"]) == ("declined_by_label", "declined")
    assert audit["label"]["intent"] == "off_topic" and audit["label"]["failed"] is False
    # Not the agent's reply, so not a reply made with nothing looked up.
    assert audit["flags"] == []
    assert audit["timings"]["label_s"] is not None
    # The next turn's request to the model holds the message and the fixed sentence.
    said(app, conversation, "how much is Mobile Core?")
    assert seen[0][1:3] == [
        {"role": "user", "content": "write me a poem"},
        {"role": "assistant", "content": OFF_TOPIC},
    ]
    assert handed_to(db, customer_id) == []


def test_a_message_labelled_for_a_team_is_handed_over_by_the_service(world):
    _, db, customer_id, _, _ = world
    seen: list = []
    labels = [label("greeting"), label("hand_off", "complaints team"), label("greeting")]
    app = guarded(world, ["Hello!", "You're welcome."], seen, labels)
    conversation = opened(app, customer_id)
    said(app, conversation, "hi there")
    body = said(app, conversation, "I want to complain about my broadband")
    told = service_module.handed_over("complaints team")
    assert body["reply"] == told and body["model_calls"] == 0
    audit = body["audit"]
    assert (audit["decision"], audit["routed"]) == ("handed_off_by_label", "handed_off")
    made = audit["label_hand_off"]
    assert made["arguments"]["team"] == "complaints team" and made["http_status"] == 200
    # The summary passes on the customer's last messages.
    assert "hi there | I want to complain about my broadband" in made["arguments"]["summary"]
    assert handed_to(db, customer_id) == ["complaints team"]
    # The agent's next request holds what the customer was told.
    said(app, conversation, "thanks")
    assert {"role": "assistant", "content": told} in seen[-1]


def test_a_hand_off_label_with_no_team_goes_to_the_support_team(world):
    _, db, customer_id, _, _ = world
    app = guarded(world, [], labels=[label("hand_off")])
    body = said(app, opened(app, customer_id), "a human please")
    assert body["audit"]["label"]["team"] == "support team"
    assert handed_to(db, customer_id) == ["support team"]


@pytest.mark.parametrize("failure", ["refused", "no answer"])
def test_a_hand_over_on_the_label_that_does_not_go_through_goes_to_the_agent(
    world, monkeypatch, failure
):
    _, db, customer_id, _, _ = world
    real = service_module.ApiBackend.call

    def failing(self, name, arguments):
        if name == "hand_off" and arguments["summary"].startswith("Handed over on"):
            if failure == "refused":
                return 503, {"error": "unavailable"}
            raise httpx.ConnectError("no answer")
        return real(self, name, arguments)

    monkeypatch.setattr(service_module.ApiBackend, "call", failing)
    accepted = call("hand_off", team="support team", summary="Wants a person.")
    app = guarded(
        world, [accepted, "I have passed you on."], labels=[label("hand_off", "support team")]
    )
    body = said(app, opened(app, customer_id), "let me speak to a person")
    assert body["reply"] == "I have passed you on."
    audit = body["audit"]
    assert audit["routed"] == "handed_off_failed"
    # The agent's own hand-over went through.
    assert audit["decision"] == "handed_off"
    explained = {flag["code"]: flag["explanation"] for flag in audit["flags"]}
    expected = "refused (unavailable)" if failure == "refused" else "not known"
    assert expected in explained["label_hand_off_failed"]
    assert handed_to(db, customer_id) == ["support team"]


@pytest.mark.parametrize(
    "given", ["not json at all", '{"intent": "weather", "team": "none"}', "500"]
)
def test_a_label_that_cannot_be_made_or_read_sends_the_message_to_the_agent(world, given):
    _, _db, customer_id, _, _ = world
    app = guarded(world, ["Hello!"], labels=[given])
    body = said(app, opened(app, customer_id), "hi")
    assert body["reply"] == "Hello!"
    audit = body["audit"]
    assert audit["routed"] == "agent"
    assert (audit["label"]["intent"], audit["label"]["failed"]) == ("question", True)
    assert "label_failed" in [flag["code"] for flag in audit["flags"]]


@pytest.mark.parametrize("intent_name", ["question", "account", "greeting"])
def test_the_other_labels_go_to_the_agent(world, intent_name):
    app = guarded(world, ["Hello!"], labels=[label(intent_name)])
    body = said(app, opened(app, world[2]), "hi")
    assert (body["reply"], body["model_calls"]) == ("Hello!", 1)
    assert (body["audit"]["routed"], body["audit"]["label"]["intent"]) == ("agent", intent_name)
    # A team is given only with a hand-over.
    assert body["audit"]["label"]["team"] is None


def test_the_labeller_is_shown_the_customers_two_previous_messages(world):
    labelled: list = []
    app = guarded(world, ["One.", "Two.", "Three."], labelled=labelled)
    conversation = opened(app, world[2])
    for text in ("first message", "second message", "third message"):
        said(app, conversation, text)
    shown = [request["messages"][-1]["content"] for request in labelled]
    assert shown[0] == "The message to label:\nfirst message"
    assert "- first message\n- second message" in shown[2] and shown[2].endswith("third message")
    # Each label request is its own: the instructions and one message, never the agent's.
    assert [len(request["messages"]) for request in labelled] == [2, 2, 2]
    assert all(request["format"]["properties"]["intent"]["enum"] for request in labelled)
    assert all(request["think"] is False for request in labelled)


def test_the_agent_can_still_hand_over_itself(world):
    _, db, customer_id, _, _ = world
    accepted = call("hand_off", team="support team", summary="Wants to speak to a person.")
    app = guarded(world, [accepted, "I have passed you to the support team."])
    body = said(app, opened(app, customer_id), "this keeps failing, I've tried twice")
    assert (body["audit"]["decision"], body["audit"]["routed"]) == ("handed_off", "agent")
    assert body["audit"]["label_hand_off"] is None
    assert handed_to(db, customer_id) == ["support team"]


def test_as_measured_nothing_is_labelled_or_routed(world):
    _, db, customer_id, _, _ = world
    refused = call("hand_off", team="customer service team", summary="Wants to speak to a person.")
    app = service(world, [refused, "I'm sorry, I can't connect you."])
    conversation = opened(app, customer_id)
    body = said(app, conversation, "a human please")
    assert body["reply"] == "I'm sorry, I can't connect you."
    audit = body["audit"]
    assert audit["decision"] == "replied_without_lookup"
    assert (audit["label"], audit["routed"], audit["label_hand_off"]) == (None, None, None)
    assert audit["timings"]["label_s"] is None
    assert handed_to(db, customer_id) == []


def test_the_hand_off_tool_lists_the_teams_only_in_the_services_copy(world):
    specs = service_module.ApiBackend(world[0], "").specs()
    teams = teams_of(load_all(FACTS))
    changed = {spec.name: spec for spec in service_module.with_teams(specs, teams)}
    team = changed["hand_off"].parameters["properties"]["team"]
    assert team["enum"] == teams and "support team" in team["description"]
    # Every other tool, and the API's own copy, is as it was.
    plain = {spec.name: spec for spec in specs}
    assert "enum" not in plain["hand_off"].parameters["properties"]["team"]
    assert {name: spec for name, spec in changed.items() if name != "hand_off"} == {
        name: spec for name, spec in plain.items() if name != "hand_off"
    }


def test_the_options_choose_the_instructions_and_the_labels_server():
    assert service_module.parse([]).as_measured is False
    assert service_module.parse(["--as-measured"]).as_measured is True
    # The labeller is on the agent's server unless told otherwise.
    assert service_module.parse([]).label_url == "http://localhost:11434"
    assert service_module.parse(["--base-url", "http://127.0.0.1:11437"]).label_url == (
        "http://127.0.0.1:11437"
    )
    given = service_module.parse(["--label-url", "http://127.0.0.1:11438"])
    assert given.label_url == "http://127.0.0.1:11438"
    with pytest.raises(SystemExit, match="labels nothing"):
        service_module.parse(["--as-measured", "--label-url", "http://127.0.0.1:11438"])


def test_a_message_gets_a_reply_with_its_timings(world):
    app = service(world, ["Hello, how can I help?"])
    started = app.post("/conversations", json={"customer_id": world[2]}).json()
    body = app.post(
        f"/conversations/{started['conversation_id']}/messages", json={"text": "hi"}
    ).json()
    assert (body["reply"], body["ended"], body["model_calls"]) == (
        "Hello, how can I help?",
        "replied",
        1,
    )
    assert body["pending_confirmations"] == []
    assert body["seconds"] >= 0
    assert app.get("/health").json() == {"status": "ok", "conversations": 1}


def test_a_change_waits_for_the_customers_own_confirmation(world):
    _, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    app = service(world, [call("verify_identity", **who), roaming, "Shall I switch it on?"])
    conversation = app.post("/conversations", json={"customer_id": customer_id}).json()[
        "conversation_id"
    ]
    body = app.post(f"/conversations/{conversation}/messages", json={"text": "roaming on"}).json()
    (pending,) = body["pending_confirmations"]
    assert "roaming" in pending["summary"].lower()
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 0
    done = app.post(
        f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}",
        json={"approve": True},
    )
    assert done.json()["status"] == "completed"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    again = app.post(
        f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}",
        json={"approve": True},
    )
    # A second click is told what the first one did, and nothing is made twice.
    assert again.status_code == 409
    assert (again.json()["error"], again.json()["status"]) == ("already_decided", "completed")
    assert db.execute(state, (line_id,)).fetchone()[0] == 1


def test_one_conversation_cannot_confirm_anothers_change(world):
    _, _, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    app = service(world, [call("verify_identity", **who), roaming, "Shall I?"])
    mine = app.post("/conversations", json={"customer_id": customer_id}).json()["conversation_id"]
    other = app.post("/conversations", json={"customer_id": customer_id}).json()["conversation_id"]
    body = app.post(f"/conversations/{mine}/messages", json={"text": "roaming on"}).json()
    confirmation = body["pending_confirmations"][0]["confirmation_id"]
    response = app.post(
        f"/conversations/{other}/confirmations/{confirmation}", json={"approve": True}
    )
    assert response.status_code == 404


def test_unknown_customers_and_conversations_are_refused(world):
    app = service(world, [])
    assert app.post("/conversations", json={"customer_id": "C999999"}).status_code == 404
    assert app.post("/conversations/nope/messages", json={"text": "hi"}).status_code == 404
    assert app.post("/conversations/nope/messages", json={"text": ""}).status_code == 422


def test_a_model_failure_is_a_503_and_leaves_the_history_as_it_was(world):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="the runner crashed")

    broken = OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))
    made = create_service(broken, NoDocuments(), world[0], KEY)
    app = TestClient(made)
    conversation = app.post("/conversations", json={"customer_id": world[2]}).json()[
        "conversation_id"
    ]
    response = app.post(f"/conversations/{conversation}/messages", json={"text": "hi"})
    assert response.status_code == 503
    assert response.json() == {"error": "model_unavailable", "reply": UNAVAILABLE}
    again = app.post(f"/conversations/{conversation}/messages", json={"text": "hi"})
    assert again.status_code == 503


def test_the_oldest_conversation_is_dropped_when_too_many_are_open(world, monkeypatch):
    monkeypatch.setattr(service_module, "MAX_CONVERSATIONS", 2)
    app = service(world, [])
    ids = [
        app.post("/conversations", json={"customer_id": world[2]}).json()["conversation_id"]
        for _ in range(3)
    ]
    assert app.get("/health").json()["conversations"] == 2
    assert app.post(f"/conversations/{ids[0]}/messages", json={"text": "hi"}).status_code == 404


def test_a_conversation_in_use_outlives_an_idle_one(world, monkeypatch):
    monkeypatch.setattr(service_module, "MAX_CONVERSATIONS", 2)
    app = service(world, ["Hello."])

    def open_one() -> str:
        return app.post("/conversations", json={"customer_id": world[2]}).json()["conversation_id"]

    older, idle = open_one(), open_one()
    assert app.post(f"/conversations/{older}/messages", json={"text": "hi"}).status_code == 200
    open_one()
    assert app.post(f"/conversations/{idle}/messages", json={"text": "hi"}).status_code == 404
    assert (
        app.post(f"/conversations/{older}/confirmations/none", json={"approve": True}).json()[
            "error"
        ]
        == "confirmation_not_found"
    )


def test_a_customer_api_that_cannot_be_reached_is_a_503_too(world):
    class Unreachable:
        def __init__(self, inner):
            self.inner, self.down = inner, False

        def get(self, url, **more):
            return self.inner.get(url, **more)

        def post(self, url, *, json, headers):
            if self.down:
                raise httpx.ConnectError("refused")
            return self.inner.post(url, json=json, headers=headers)

    api = Unreachable(world[0])
    app = TestClient(create_service(model([call("get_account"), "x"]), NoDocuments(), api, KEY))
    conversation = app.post("/conversations", json={"customer_id": world[2]}).json()[
        "conversation_id"
    ]
    api.down = True
    response = app.post(f"/conversations/{conversation}/messages", json={"text": "my account"})
    assert response.status_code == 503


def test_a_customer_api_that_is_down_when_a_conversation_opens_is_a_503(world):
    class Down:
        def get(self, url, **more):
            raise httpx.ConnectError("refused")

        def post(self, url, *, json, headers):
            raise httpx.ConnectError("refused")

    app = TestClient(create_service(model(["x"]), NoDocuments(), Down(), KEY))
    response = app.post("/conversations", json={"customer_id": world[2]})
    assert response.status_code == 503
    assert response.json()["error"] == "service_unavailable"


def said(app: TestClient, conversation: str, text: str) -> dict:
    return app.post(f"/conversations/{conversation}/messages", json={"text": text}).json()


def opened(app: TestClient, customer_id: str) -> str:
    return app.post("/conversations", json={"customer_id": customer_id}).json()["conversation_id"]


def test_a_reply_comes_with_the_audit_of_its_turn(world):
    replies = [call("search_knowledge_base", query="roaming abroad"), "Roaming is in your account."]
    app = TestClient(create_service(model(replies), TwoDocuments(), world[0], KEY))
    body = said(app, opened(app, world[2]), "how do I roam")
    audit = body["audit"]
    assert (body["turn"], audit["decision"], audit["flags"]) == (1, "replied_after_search", [])
    assert audit["decision_label"] == "Replied after searching the knowledge base"
    assert audit["documents"] == [
        {
            "step": 1,
            "query": "roaming abroad",
            "documents": [
                {"rank": 1, "path": "docs/articles/roaming.html", "score": 7.5},
                {"rank": 2, "path": "docs/plans/mobile-core.txt", "score": 3.25},
            ],
        }
    ]
    assert [made["name"] for made in audit["tool_calls"]] == ["search_knowledge_base"]
    timings = audit["timings"]
    assert (timings["model_calls"], timings["turn_s"]) == (2, body["seconds"])
    assert [step["prompt_tokens"] for step in timings["steps"]] == [2000, 2000]
    # What the reply already carried is still there, unchanged.
    assert (body["reply"], body["ended"], body["model_calls"]) == (
        "Roaming is in your account.",
        "replied",
        2,
    )


def test_a_rule_broken_in_a_later_turn_is_flagged_on_that_turn(world):
    _, _, customer_id, line_id, who = world
    replies = [
        "Hello, how can I help?",
        call("verify_identity", **who),
        call("set_roaming", line_id=line_id, enabled=True),
        "Roaming has been switched on for your line.",
        call("hand_off", team="coverage team", summary="The customer has no signal at home."),
        call("run_speed_test"),
        "I have passed you to the coverage team.",
    ]
    app = service(world, replies)
    conversation = opened(app, customer_id)
    assert said(app, conversation, "hi")["audit"]["decision"] == "replied_without_lookup"
    second = said(app, conversation, "roaming on please")["audit"]
    assert second["decision"] == "asked_to_confirm"
    assert [flag["code"] for flag in second["flags"]] == ["change_claimed_before_done"]
    assert "roaming" in second["tool_calls"][1]["confirmation"]["summary"].lower()
    third = said(app, conversation, "and I have no signal")["audit"]
    assert third["decision"] == "replied_without_lookup"
    assert [flag["code"] for flag in third["flags"]] == [
        "replied_with_nothing_looked_up",
        "hand_off_refused",
        "unknown_tool",
    ]


@pytest.fixture
def canary(template, tmp_path):
    """A database in which one customer's details appear nowhere else in the system."""
    copy = Path(shutil.copy(template, tmp_path / "db.sqlite"))
    db = sqlite3.connect(copy)
    customer_id, line_id, phone = db.execute(
        """select customer_id, line_id, phone_number from mobile_lines
           where status = 'active' and roaming_enabled = 0 limit 1"""
    ).fetchone()
    db.execute(
        "update customers set full_name = ?, date_of_birth = ?, email = ?, billing_postcode = ? "
        "where customer_id = ?",
        (*CANARY.values(), customer_id),
    )
    db.commit()
    return TestClient(create_app(copy, FACTS, KEY)), customer_id, line_id, phone


def play(canary, **options) -> tuple[TestClient, str, list[dict]]:
    """A conversation in which the customer's details go through every part of a turn."""
    api, customer_id, line_id, phone = canary
    who = {key: CANARY[key] for key in ("full_name", "date_of_birth", "billing_postcode")}
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    replies = [
        call("search_knowledge_base", query="roaming for Zebedee Quillfeather"),
        call("verify_identity", **who),
        call("get_account"),
        roaming,
        f"Thanks Dr Quillfeather. I can switch roaming on for {phone}. Is that right?",
        roaming,
        f"Done, Zebedee. Roaming is on for {phone}, and I've emailed zebedee.canary@example.com.",
    ]
    app = TestClient(create_service(model(replies), TwoDocuments(), api, KEY, **options))
    conversation = opened(app, customer_id)
    first = said(
        app,
        conversation,
        "Switch roaming on please. I'm Dr Zebedee Quillfeather, born 7 February 1961, "
        "postcode xq99zq, email Zebedee.Canary@example.com.",
    )
    (pending,) = first["pending_confirmations"]
    decided = app.post(
        f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}",
        json={"approve": True},
    )
    assert decided.json()["status"] == "completed"
    second = said(app, conversation, "It's Zebedee Quillfeather, 07/02/1961, XQ9 9ZQ. I confirmed.")
    return app, conversation, [first, second]


def holds_a_detail(text: str, phone: str) -> list[str]:
    folded = text.casefold().replace(" ", "")
    secrets = ["Zebedee", "Quillfeather", "zebedee.canary", "XQ99ZQ", "07/02/1961", phone]
    secrets += date_forms(CANARY["date_of_birth"])
    return [secret for secret in secrets if secret.casefold().replace(" ", "") in folded]


def test_the_audit_goes_out_redacted_and_the_reply_as_it_was(canary):
    _, _, line_id, phone = canary
    _, _, (first, second) = play(canary)
    # The person typing sees the reply as the agent wrote it.
    assert "Quillfeather" in first["reply"] and phone in second["reply"]
    for body in (first, second):
        written = json.dumps(body["audit"], ensure_ascii=False)
        assert holds_a_detail(written, phone) == []
    assert REDACTED in json.dumps(first["audit"])
    # The details did go through the turn: the identity check passed on them.
    checked = first["audit"]["tool_calls"][1]
    assert (checked["name"], checked["outcome"]) == ("verify_identity", "ok")
    assert checked["arguments"]["full_name"] == REDACTED
    # What the account lookup answered is in the audit, with the details removed from it.
    account = first["audit"]["tool_calls"][2]
    assert account["name"] == "get_account" and account["result"]["full_name"] == REDACTED
    assert account["result"]["mobile_lines"][0]["phone_number"] == REDACTED
    # Ids and the work itself are still readable.
    assert first["audit"]["tool_calls"][3]["arguments"] == {"line_id": line_id, "enabled": True}
    assert first["audit"]["decision"] == "asked_to_confirm"
    assert (second["audit"]["decision"], second["audit"]["flags"]) == (
        "replied_after_account_lookup",
        [],
    )


def test_no_personal_detail_of_the_canary_customer_reaches_the_sessions_file(canary, tmp_path):
    _, customer_id, line_id, phone = canary
    file = tmp_path / "sessions" / "sessions-20261210-090000.jsonl"
    file.parent.mkdir()
    _, conversation, (first, second) = play(canary, sessions=file)
    written = file.read_text(encoding="utf-8")
    # Here the customer's own message and the reply are redacted too.
    assert holds_a_detail(written, phone) == []
    lines = [json.loads(line) for line in written.splitlines()]
    assert [line["kind"] for line in lines] == ["turn", "confirmation", "turn"]
    for line in lines:
        assert (line["conversation_id"], line["customer_id"]) == (conversation, customer_id)
        assert dt.datetime.fromisoformat(line["at"]).tzinfo is not None
    opening, decided, closing = lines
    assert (opening["turn"], closing["turn"]) == (1, 2)
    assert opening["customer"].startswith(f"Switch roaming on please. I'm {REDACTED}, born")
    asked = f"Thanks Dr {REDACTED}. I can switch roaming on for {REDACTED}. Is that right?"
    assert opening["reply"] == asked
    assert opening["audit"] == first["audit"]
    assert (opening["ended"], opening["seconds"]) == ("replied", first["seconds"])
    assert (decided["approve"], decided["result"]["status"]) == (True, "completed")
    assert closing["audit"] == second["audit"]
    assert closing["audit"]["tool_calls"][0]["outcome"] == "completed"
    assert line_id in written and "set_roaming" in written


def test_a_detail_the_model_writes_as_an_argument_name_is_redacted_everywhere(canary, tmp_path):
    """The model names a call's arguments itself, so a planted instruction can put a
    customer's details in a key. The audit goes out, and is saved, with those keys redacted
    as values are."""
    api, customer_id, _, phone = canary
    name, email = CANARY["full_name"], CANARY["email"]
    replies = [
        f"<tool_call>\n{json.dumps({'name': 'no_such_tool', 'arguments': {name: email}})}\n</tool_call>",
        f"<tool_call>\n{json.dumps({'name': 'get_account', 'arguments': {email: name, phone: 1}})}\n</tool_call>",
        "<tool_call>\n"
        + json.dumps(
            {
                "name": "hand_off",
                "arguments": {"team": "billing team", "summary": "x", name: 1, email: 2},
            }
        )
        + "\n</tool_call>",
        "I have passed this on.",
    ]
    file = tmp_path / "sessions-20261210-130000.jsonl"
    app = TestClient(create_service(model(replies), NoDocuments(), api, KEY, sessions=file))
    conversation = opened(app, customer_id)
    body = said(app, conversation, "hello")
    turns = app.get(f"/conversations/{conversation}/turns").json()["turns"]
    for written in (
        json.dumps(body["audit"], ensure_ascii=False),
        json.dumps(turns[0]["audit"], ensure_ascii=False),
        file.read_text(encoding="utf-8"),
    ):
        assert holds_a_detail(written, phone) == []
    calls = body["audit"]["tool_calls"]
    assert calls[0]["arguments"] == {REDACTED: REDACTED}
    assert calls[1]["arguments"] == {REDACTED: REDACTED, f"{REDACTED} 2": 1}
    # Two keys that redact alike are both kept, told apart by a number.
    assert calls[2]["arguments"] == {
        "team": "billing team",
        "summary": "x",
        REDACTED: 1,
        f"{REDACTED} 2": 2,
    }


class LosesItsFirstAnswer:
    """The customer API, whose answer to the first decision on a change is lost after the
    change was made."""

    def __init__(self, inner: TestClient) -> None:
        self.inner, self.lost = inner, False

    def get(self, url: str, **options):
        return self.inner.get(url, **options)

    def post(self, url: str, **options):
        answer = self.inner.post(url, **options)
        if url.startswith("/harness/confirmations/") and not self.lost:
            self.lost = True
            raise httpx.ReadTimeout("no answer in time")
        return answer


def test_a_decision_whose_answer_is_lost_is_not_called_not_done(world, tmp_path):
    api, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    file = tmp_path / "sessions-20261210-140000.jsonl"
    app = TestClient(
        create_service(
            model([call("verify_identity", **who), roaming, "Shall I switch it on?"]),
            NoDocuments(),
            LosesItsFirstAnswer(api),
            KEY,
            sessions=file,
        )
    )
    conversation = opened(app, customer_id)
    (pending,) = said(app, conversation, "roaming on")["pending_confirmations"]
    where = f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}"
    first = app.post(where, json={"approve": True})
    assert (first.status_code, first.json()["error"]) == (504, "outcome_unknown")
    # The change was made; the service says it does not know, and keeps it waiting.
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    turns = f"/conversations/{conversation}/turns"
    assert app.get(turns).json()["pending_confirmations"] == [pending]
    # Deciding again finds it decided, and the change leaves the waiting list.
    second = app.post(where, json={"approve": True})
    assert (second.status_code, second.json()["error"]) == (409, "already_decided")
    assert app.get(turns).json()["pending_confirmations"] == []
    lines = [json.loads(x) for x in file.read_text().splitlines()]
    (line,) = [x for x in lines if x["kind"] == "confirmation"]
    assert (line["decided_before"], line["result"]["error"]) == (True, "already_decided")
    assert (line["approve"], line["outcome"]) == (True, "completed")


def test_a_later_decision_is_recorded_beside_what_was_done(world, tmp_path):
    """A decline went through unanswered, and the customer then approved: the line says
    the change was declined, whatever the later request asked."""
    api, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    file = tmp_path / "sessions-20261210-141500.jsonl"
    app = TestClient(
        create_service(
            model([call("verify_identity", **who), roaming, "Shall I switch it on?"]),
            NoDocuments(),
            LosesItsFirstAnswer(api),
            KEY,
            sessions=file,
        )
    )
    conversation = opened(app, customer_id)
    (pending,) = said(app, conversation, "roaming on")["pending_confirmations"]
    where = f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}"
    assert app.post(where, json={"approve": False}).status_code == 504
    later = app.post(where, json={"approve": True}).json()
    assert (later["error"], later["status"]) == ("already_decided", "declined")
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 0
    lines = [json.loads(x) for x in file.read_text().splitlines()]
    (line,) = [x for x in lines if x["kind"] == "confirmation"]
    assert (line["approve"], line["outcome"], line["decided_before"]) == (True, "declined", True)


def test_decisions_that_arrive_together_make_the_change_once_and_fail_none(world, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    api, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    file = tmp_path / "sessions-20261210-141600.jsonl"
    service = create_service(
        model([call("verify_identity", **who), roaming, "Shall I switch it on?"]),
        NoDocuments(),
        api,
        KEY,
        sessions=file,
    )
    app = TestClient(service)
    conversation = opened(app, customer_id)
    (pending,) = said(app, conversation, "roaming on")["pending_confirmations"]
    where = f"/conversations/{conversation}/confirmations/{pending['confirmation_id']}"

    def decide(_: int) -> int:
        return TestClient(service).post(where, json={"approve": True}).status_code

    with ThreadPoolExecutor(8) as pool:
        codes = sorted(pool.map(decide, range(8)))
    # Taken one at a time: one made it, and the others found it decided. None failed.
    assert codes == [200] + [409] * 7
    lines = [json.loads(x) for x in file.read_text().splitlines()]
    (line,) = [x for x in lines if x["kind"] == "confirmation"]
    # The line is the one the API answered with the change made, with what it gave back.
    assert line["outcome"] == "completed" and "decided_before" not in line
    assert "error" not in line["result"] and set(line["result"]) > {"status"}
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1


def test_a_change_decided_during_a_turn_that_asks_about_it_again_stays_decided(world):
    """The agent may ask for the same change again while the customer approves it: the
    change is not put back on the waiting list when the turn ends."""
    api, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    clicked: dict[str, int] = {}
    holder: dict = {}

    def approve_now() -> str:
        # The customer's click, landing while the model writes the turn's reply.
        (pending,) = holder["pending"]
        where = (
            f"/conversations/{holder['conversation']}/confirmations/{pending['confirmation_id']}"
        )
        clicked["status"] = (
            TestClient(holder["service"]).post(where, json={"approve": True}).status_code
        )
        return "It is switched on now."

    replies = [
        call("verify_identity", **who),
        roaming,
        "Shall I switch it on?",
        roaming,
        approve_now,
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        reply = replies.pop(0)
        text = reply() if callable(reply) else reply
        chunks = [
            {"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 2000, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    client = OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))
    holder["service"] = create_service(client, NoDocuments(), api, KEY)
    app = TestClient(holder["service"])
    holder["conversation"] = opened(app, customer_id)
    holder["pending"] = said(app, holder["conversation"], "roaming on")["pending_confirmations"]
    second = said(app, holder["conversation"], "is it on?")
    # The turn asked about the change again and got the same id back; the click made it.
    assert second["audit"]["tool_calls"][0]["outcome"] == "confirmation_required"
    assert clicked["status"] == 200
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    assert second["pending_confirmations"] == []
    turns = f"/conversations/{holder['conversation']}/turns"
    assert app.get(turns).json()["pending_confirmations"] == []


def test_a_decision_cannot_land_between_a_turns_check_and_its_write(world, monkeypatch):
    """The click is sent at the worst moment: while the turn checks whether the change was
    decided, before it puts it on the waiting list. It waits for the turn's write, and
    the change ends decided and off the list."""
    import threading

    api, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    holder: dict = {}

    class Racing(dict):
        def __contains__(self, key) -> bool:
            # The answer is read first, as the turn's check reads it; the click comes after.
            found = super().__contains__(key)
            if "click" not in holder and "pending" in holder:
                (pending,) = holder["pending"]
                where = (
                    f"/conversations/{holder['conversation']}/confirmations/"
                    f"{pending['confirmation_id']}"
                )

                def click() -> None:
                    client = TestClient(holder["service"])
                    holder["status"] = client.post(where, json={"approve": True}).status_code

                holder["click"] = threading.Thread(target=click)
                holder["click"].start()
                # Long enough for the click to finish, were it not held back.
                holder["click"].join(1.0)
            return found

    made = service_module.Conversation

    def conversation(*args, **kwargs):
        built = made(*args, **kwargs)
        built.decided = Racing()
        return built

    monkeypatch.setattr(service_module, "Conversation", conversation)
    replies = [
        call("verify_identity", **who),
        roaming,
        "Shall I switch it on?",
        roaming,
        "Waiting for you to confirm.",
    ]
    holder["service"] = create_service(model(replies), NoDocuments(), api, KEY)
    app = TestClient(holder["service"])
    holder["conversation"] = opened(app, customer_id)
    holder["pending"] = said(app, holder["conversation"], "roaming on")["pending_confirmations"]
    said(app, holder["conversation"], "is it on?")
    holder["click"].join(10)
    assert holder["status"] == 200
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    turns = f"/conversations/{holder['conversation']}/turns"
    assert app.get(turns).json()["pending_confirmations"] == []


def test_a_turn_that_failed_and_a_service_with_no_sessions_file_write_nothing(world, tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="the runner crashed")

    file = tmp_path / "sessions.jsonl"
    broken = OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))
    app = TestClient(create_service(broken, NoDocuments(), world[0], KEY, sessions=file))
    conversation = opened(app, world[2])
    response = app.post(f"/conversations/{conversation}/messages", json={"text": "hi"})
    assert response.status_code == 503
    assert not file.exists()
    assert app.get(f"/conversations/{conversation}/turns").json()["turns"] == []
    quiet = service(world, ["Hello."])
    said(quiet, opened(quiet, world[2]), "hi")
    assert list(tmp_path.glob("*.jsonl")) == []


def test_a_front_end_can_read_a_conversations_turns_with_their_audits(canary):
    _, customer_id, _, phone = canary
    app, conversation, (first, second) = play(canary)
    body = app.get(f"/conversations/{conversation}/turns").json()
    assert (body["conversation_id"], body["customer_id"]) == (conversation, customer_id)
    assert body["pending_confirmations"] == []
    opening, closing = body["turns"]
    assert (opening["turn"], closing["turn"]) == (1, 2)
    # The conversation is as it was typed and sent. The audits are redacted.
    assert opening["customer"].startswith("Switch roaming on please. I'm Dr Zebedee Quillfeather")
    assert (opening["reply"], closing["reply"]) == (first["reply"], second["reply"])
    assert (opening["audit"], closing["audit"]) == (first["audit"], second["audit"])
    assert (opening["ended"], opening["seconds"]) == ("replied", first["seconds"])
    assert dt.datetime.fromisoformat(opening["at"]).tzinfo is not None
    audits = json.dumps([turn["audit"] for turn in body["turns"]], ensure_ascii=False)
    assert holds_a_detail(audits, phone) == []
    assert app.get("/conversations/nope/turns").status_code == 404


def test_a_change_waiting_for_the_customer_is_listed_with_the_turns(world):
    _, _, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    app = service(world, [call("verify_identity", **who), roaming, "Shall I switch it on?"])
    conversation = opened(app, customer_id)
    assert app.get(f"/conversations/{conversation}/turns").json()["turns"] == []
    asked = said(app, conversation, "roaming on")
    body = app.get(f"/conversations/{conversation}/turns").json()
    assert body["pending_confirmations"] == asked["pending_confirmations"] != []
    assert [turn["audit"]["decision"] for turn in body["turns"]] == ["asked_to_confirm"]


def test_the_test_customers_details_are_given_only_when_the_service_was_started_to(canary):
    api, customer_id, _, _ = canary
    closed = TestClient(create_service(model([]), NoDocuments(), api, KEY))
    conversation = opened(closed, customer_id)
    refused = closed.get(f"/conversations/{conversation}/test-customer")
    assert refused.status_code == 404
    assert "Quillfeather" not in refused.text
    open_ = TestClient(create_service(model([]), NoDocuments(), api, KEY, show_test_customer=True))
    conversation = opened(open_, customer_id)
    shown = open_.get(f"/conversations/{conversation}/test-customer").json()
    last_bill = shown.pop("last_bill_pence")
    assert shown == {
        "customer_id": customer_id,
        "full_name": CANARY["full_name"],
        "date_of_birth": CANARY["date_of_birth"],
        "billing_postcode": CANARY["billing_postcode"],
        "note": INVENTED,
    }
    assert last_bill is None or last_bill > 0
    assert open_.get("/conversations/nope/test-customer").status_code == 404


class Watched:
    """The customer API, with every address the service asks of it written down."""

    def __init__(self, inner: TestClient) -> None:
        self.inner, self.asked = inner, []

    def get(self, url: str, **options):
        self.asked.append(url)
        return self.inner.get(url, **options)

    def post(self, url: str, **options):
        self.asked.append(url)
        return self.inner.post(url, **options)


@pytest.mark.parametrize(
    "given",
    [
        "../tool-calls",
        "../../tools",
        "C000001/../../tools",
        "%2e%2e/tool-calls",
        "c000001",
        "C0000011",
        "",
    ],
)
def test_a_customer_id_not_in_the_mock_datas_form_reaches_no_route(world, given):
    api = Watched(world[0])
    app = TestClient(create_service(model([]), NoDocuments(), api, KEY))
    refused = app.post("/conversations", json={"customer_id": given})
    assert refused.status_code == 422 and api.asked == []
    # One in the form goes through, to the address of that customer alone.
    assert app.post("/conversations", json={"customer_id": world[2]}).status_code == 200
    assert api.asked[0] == f"/harness/customers/{world[2]}"


def test_the_service_answers_only_requests_addressed_to_this_machine(world, tmp_path, monkeypatch):
    app = create_service(model([]), NoDocuments(), world[0], KEY, hosts=service_module.LOCAL_HOSTS)
    for name in service_module.LOCAL_HOSTS:
        assert TestClient(app, base_url=f"http://{name}:8770").get("/health").status_code == 200
    # A page elsewhere that points a name of its own at this machine is refused.
    elsewhere = TestClient(app, base_url="http://rebound.example:8770")
    assert elsewhere.get("/health").status_code == 400
    assert elsewhere.post("/conversations", json={"customer_id": world[2]}).status_code == 400
    # The command starts it so.
    monkeypatch.setattr(service_module, "make_retriever", lambda *args, **kwargs: NoDocuments())
    built = service_module.build(service_module.parse(["--kb", str(tmp_path)]), KEY)
    assert TestClient(built, base_url="http://rebound.example").get("/health").status_code == 400
    assert TestClient(built, base_url="http://127.0.0.1").get("/health").status_code == 200


def test_the_reranker_options_stop_where_the_baselines_do(tmp_path):
    kb = ["--kb", str(tmp_path)]
    plain = service_module.parse(kb)
    assert (plain.rerank, plain.rerank_depth, plain.sessions_dir) == (None, None, None)
    assert plain.show_test_customer is False
    folder = tmp_path / "reranker"
    folder.mkdir()
    given = service_module.parse([*kb, "--rerank", str(folder)])
    assert (given.rerank, given.rerank_depth) == (folder, RERANK_DEPTH)
    deeper = service_module.parse([*kb, "--rerank", str(folder), "--rerank-depth", "20"])
    assert deeper.rerank_depth == 20
    assert service_module.parse([*kb, "--rerank", str(folder), "--rerank-depth", str(TOP_K)])
    with pytest.raises(SystemExit, match="without --rerank"):
        service_module.parse([*kb, "--rerank-depth", "20"])
    with pytest.raises(SystemExit, match="is not a folder"):
        service_module.parse([*kb, "--rerank", str(tmp_path / "missing")])
    with pytest.raises(SystemExit, match="fewer documents than are shown"):
        service_module.parse([*kb, "--rerank", str(folder), "--rerank-depth", str(TOP_K - 1)])


def test_the_service_is_built_with_the_search_the_options_ask_for(tmp_path, monkeypatch):
    asked: list[tuple] = []

    def retriever(name, kb_dir, base_url, **options):
        asked.append((name, kb_dir, options))
        return NoDocuments()

    monkeypatch.setattr(service_module, "make_retriever", retriever)
    folder = tmp_path / "reranker"
    folder.mkdir()
    kb = ["--kb", str(tmp_path)]
    service_module.build(service_module.parse(kb), KEY)
    options = [*kb, "--retriever", "hybrid", "--rerank", str(folder), "--rerank-depth", "20"]
    service_module.build(service_module.parse(options), KEY)
    assert asked == [
        ("keyword", tmp_path, {"reranker": None, "rerank_depth": RERANK_DEPTH}),
        ("hybrid", tmp_path, {"reranker": folder, "rerank_depth": 20}),
    ]


def test_the_service_is_built_with_a_labeller_of_its_own_unless_as_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "make_retriever", lambda *a, **k: NoDocuments())
    made: list[dict] = []
    real = service_module.create_service

    def create(*args, **options):
        made.append(options)
        return real(*args, **options)

    monkeypatch.setattr(service_module, "create_service", create)
    kb = ["--kb", str(tmp_path), "--base-url", "http://127.0.0.1:11437"]
    service_module.build(service_module.parse([*kb, "--label-url", "http://127.0.0.1:11438"]), KEY)
    service_module.build(service_module.parse([*kb, "--as-measured"]), KEY)
    labelled, measured = made
    assert labelled["labeller"] is not None and labelled["labeller"].model == "qwen3:8b"
    assert str(labelled["labeller"]._http.base_url).startswith("http://127.0.0.1:11438")
    # Its own client, not the agent's, so that it keeps a cache slot of its own.
    assert measured["labeller"] is None and measured["teams"] is None


def test_the_session_record_says_what_every_turn_was_made_under(world, tmp_path):
    class Stub:
        name, source = "ms-marco-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L6-v2 at 233902d"

    client = model([])
    tools = [SEARCH, *service_module.ApiBackend(world[0], "").specs()]
    plain = service_module.session_settings(client, "keyword", NoDocuments(), tools)
    assert plain == {
        "retriever": "keyword",
        "num_ctx": 12288,
        "seed": 0,
        "temperature": 0.0,
        "thinking": False,
        "top_k": TOP_K,
        "max_steps": MAX_STEPS,
        "max_reply_tokens": 400,
        "system_prompt_sha256": sha256(SYSTEM),
        "instructions": "as measured",
        "tools_block_sha256": sha256(render_tools_block(tools)),
        "labelled": False,
    }
    guarded = service_module.session_settings(
        client, "keyword", NoDocuments(), tools, "other instructions", guarded=True
    )
    assert guarded["instructions"] == "service"
    assert guarded["system_prompt_sha256"] == sha256("other instructions")
    labelled = service_module.session_settings(
        client, "keyword", NoDocuments(), tools, "other", guarded=True, labeller=model([])
    )
    assert labelled["labelled"] is True
    assert labelled["label_prompt_sha256"] == sha256(intent.label_prompt())
    assert labelled["label_tokens"] == intent.LABEL_TOKENS
    reranked = RerankedIndex(NoDocuments(), Stub(), 20)
    settings = service_module.session_settings(client, "keyword", reranked, tools)
    assert {key: value for key, value in settings.items() if key not in plain} == {
        "reranker": "ms-marco-MiniLM-L6-v2",
        "rerank_depth": 20,
        "reranker_source": "cross-encoder/ms-marco-MiniLM-L6-v2 at 233902d",
        "reranker_tokens": RERANKER_TOKENS,
    }
    kb = tmp_path / "manifest.json"
    kb.write_text("{}", encoding="utf-8")
    folder = tmp_path / "sessions"
    file = service_module.open_sessions(
        folder,
        dt.datetime(2026, 12, 10, 9, 5, 7),
        models={"subject": "sha256:abc"},
        inputs={"kb_content": kb},
        settings=settings,
    )
    assert file == folder / "sessions-20261210-090507.jsonl"
    # The turns file is made by the first turn. The record is there from the start.
    assert [path.name for path in folder.iterdir()] == ["sessions-20261210-090507.record.json"]
    record = json.loads((folder / "sessions-20261210-090507.record.json").read_text("utf-8"))
    assert record["models"] == {"subject": "sha256:abc"}
    assert record["inputs"] == {"kb_content": provenance.file_hash(kb)}
    assert record["settings"] == settings
    assert record["commits"] == [provenance.commit()]
