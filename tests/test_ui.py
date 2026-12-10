"""The page over the agent service: its handlers against the real service in process, and
a check that serving it sends nothing off this machine."""

import json
import shutil
import socket
import sqlite3
import time
from html.parser import HTMLParser
from pathlib import Path

import gradio as gr
import httpx
import pytest
from fastapi.testclient import TestClient

from chihozhwagroup import mockdata, ui
from chihozhwagroup.api import create_app
from chihozhwagroup.ollama import OllamaClient
from chihozhwagroup.retrieval import Hit
from chihozhwagroup.service import INVENTED, create_service

FACTS = Path(__file__).parent.parent / "facts"
KEY = "test-harness-key-0123456789"


class HostileDocument:
    """A document whose path holds markup: the page shows a document's path, never its text."""

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [Hit(f"docs/{HOSTILE}.html", "Roaming is switched on in your account.", 1.0)]


class TwoDocuments:
    def search(self, query: str, k: int = 5) -> list[Hit]:
        return [
            Hit("docs/articles/roaming.html", "Roaming is switched on in your account.", 7.5),
            Hit("docs/plans/a|b`c.txt", "A path with a bar and a backtick in it.", 3.25),
        ]


def call(name: str, **arguments) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def model(replies: list[str]) -> OllamaClient:
    waiting = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        if not waiting:
            return httpx.Response(500, json={"error": "no reply left"})
        chunks = [
            {"message": {"role": "assistant", "content": waiting.pop(0)}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 2000, "eval_count": 9},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode())

    return OllamaClient("subject", num_ctx=12288, transport=httpx.MockTransport(handler))


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("mock")
    mockdata.build(FACTS, out, customers=50)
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


def page(world, replies: list[str], show_test_customer: bool = True) -> ui.Page:
    service = create_service(
        model(replies), TwoDocuments(), world[0], KEY, show_test_customer=show_test_customer
    )
    return ui.Page(ui.Service(TestClient(service)))


# The tags the page writes itself. Anything else in its HTML came from the service.
OWN_TAGS = {
    "h2",
    "h3",
    "p",
    "strong",
    "em",
    "code",
    "ul",
    "li",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
}
HOSTILE = (
    "`` ![m](http://leak.invalid/md.png) <img src=http://leak.invalid/html.png> "
    "[l](http://leak.invalid/link) http://leak.invalid/auto ${x} $$y$$"
)


class Markup(HTMLParser):
    """Every tag and attribute in a piece of HTML, and its text."""

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: set[str] = set()
        self.attributes: list[tuple[str, str | None]] = []
        self.text = ""
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        self.attributes += attrs

    def handle_data(self, data):
        self.text += data


def only_own_markup(text: str) -> str:
    """Check that a piece of the page holds only the page's own tags, with no attribute
    on any of them, and give its text."""
    found = Markup(text)
    assert found.tags <= OWN_TAGS, found.tags - OWN_TAGS
    assert found.attributes == []
    return found.text


def test_a_conversation_shows_the_reply_and_the_audit_of_its_turn(world):
    customer_id = world[2]
    shown = page(world, [call("search_knowledge_base", query="roaming"), "Roaming is on."])
    cid, chat, status, customer, *_ = shown.start(customer_id)
    assert cid and chat == [] and customer_id in status
    assert world[4]["full_name"] in only_own_markup(customer)
    assert INVENTED in only_own_markup(customer)

    box, chat, status, turn, audit, raw, pending = shown.send("is roaming on?", cid, chat)
    assert box == ""
    assert chat == [
        {"role": "user", "content": "is roaming on?"},
        {"role": "assistant", "content": "Roaming is on."},
    ]
    assert "Replied after searching the knowledge base" in status
    assert turn["value"] == "1" and turn["choices"] == ["1"]
    assert raw["decision"] == "replied_after_search"
    assert "<td>1</td><td><code>docs/articles/roaming.html</code></td><td>7.500</td>" in audit
    # A path that holds a bar or a backtick is shown as it is.
    assert "<code>docs/plans/a|b`c.txt</code>" in audit
    assert "None raised." in only_own_markup(audit) and pending["choices"] == []

    again, raw_again = shown.show_turn("1", cid)
    assert again == audit and raw_again == raw
    assert "no turn 2" in shown.show_turn("2", cid)[0]
    # Read again from the service, the conversation is the same.
    _, held, turn, again, raw_again, _ = shown.refresh(cid)
    assert held == chat and turn["value"] == "1" and again == audit and raw_again == raw


def test_a_change_is_approved_from_the_page_and_leaves_the_pending_list(world):
    _, db, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    shown = page(world, [call("verify_identity", **who), roaming, "Shall I switch it on?"])
    cid = shown.start(customer_id)[0]
    *_, raw, pending = shown.send("switch roaming on", cid, [])
    assert raw["decision"] == "asked_to_confirm"
    ((summary, confirmation_id),) = pending["choices"]
    assert "roaming" in summary.lower()
    # The audit of the turn has the customer's details removed.
    assert who["full_name"] not in json.dumps(raw)

    status, after = shown.decide(confirmation_id, True, cid)
    assert "Approved" in status and after["choices"] == []
    state = "select roaming_enabled from mobile_lines where line_id = ?"
    assert db.execute(state, (line_id,)).fetchone()[0] == 1
    assert "Decided already" in shown.decide(confirmation_id, True, cid)[0]


def test_without_the_test_route_no_details_are_shown(world):
    shown = page(world, [], show_test_customer=False)
    _, _, _, customer, *_ = shown.start(world[2])
    assert "--show-test-customer" in only_own_markup(customer)
    assert world[4]["full_name"] not in customer


def test_a_failed_turn_keeps_the_message_to_send_again(world):
    shown = page(world, [])
    cid = shown.start(world[2])[0]
    box, chat, status, *_ = shown.send("hello", cid, [])
    assert box == "hello" and chat == [] and "No reply" in status


def test_an_unknown_customer_or_no_conversation_is_said_plainly(world):
    shown = page(world, [])
    cid, _, status, *_ = shown.start("C999999")
    assert cid is None and "Not started" in status
    assert ui.NO_CONVERSATION in shown.send("hello", None, [])[2]
    assert ui.NO_CONVERSATION in shown.decide("CONF-1", True, None)[0]


def test_a_service_that_does_not_answer_is_said_plainly():
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(refused))
    cid, _, status, *_ = ui.Page(ui.Service(http)).start("C000001")
    assert cid is None and ui.NO_SERVICE in status


def test_markup_written_by_the_model_or_the_customer_never_acts_as_markup(world):
    """A planted instruction could have the model write an image whose address carries
    data off the machine. Wherever it writes, the page shows the text and no tag."""
    hostile_turn = [
        call("search_knowledge_base", query=HOSTILE),
        call(HOSTILE, line_id="L1"),
        call("hand_off", team=HOSTILE, summary="The customer asked for a person."),
        f"Reply {HOSTILE}",
    ]
    service = create_service(
        model(hostile_turn), HostileDocument(), world[0], KEY, show_test_customer=True
    )
    shown = ui.Page(ui.Service(TestClient(service)))
    cid = shown.start(world[2])[0]
    _, chat, status, _, audit, raw, _ = shown.send(f"hi {HOSTILE}", cid, [])
    assert raw["decision"] == "replied_after_search"
    assert {flag["code"] for flag in raw["flags"]} == {"unknown_tool", "hand_off_refused"}
    for piece in (status, audit, shown.show_turn("1", cid)[0], shown.refresh(cid)[0]):
        only_own_markup(piece)
    # Each place the model wrote is shown as text: the query, the tool, the team.
    # The query, the document's path, the tool's name, the flag on it, the flag on the
    # team, and the results.
    assert only_own_markup(audit).count("![m](http://leak.invalid/md.png)") >= 5
    assert f"docs/{HOSTILE}.html" in only_own_markup(audit)
    # The chat is given escaped text, and shows it with no rendering at all.
    for message in chat:
        assert "<" not in message["content"] and "$" not in message["content"]
        assert Markup(message["content"]).tags == set()
    assert Markup(chat[1]["content"]).text == f"Reply {HOSTILE}"
    chatbot = [
        b for b in ui.build(ui.Service(world[0])).blocks.values() if isinstance(b, gr.Chatbot)
    ]
    assert [(c.render_markdown, c.latex_delimiters) for c in chatbot] == [(False, [])]


class Slow:
    """The service as a client sees it when a turn runs past the wait: the request is sent
    and the turn made, and the answer never comes back."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def get(self, url: str):
        return self.inner.get(url)

    def post(self, url: str, *, json):
        answer = self.inner.post(url, json=json)
        if url.endswith("/messages"):
            raise httpx.ReadTimeout("no answer in time")
        return answer


def test_a_reply_that_runs_past_the_wait_is_not_sent_twice(world):
    service = create_service(model(["Hello."]), TwoDocuments(), world[0], KEY)
    shown = ui.Page(ui.Service(Slow(TestClient(service))))
    cid = shown.start(world[2])[0]
    box, chat, status, *_ = shown.send("hello", cid, [])
    # The box is emptied and the chat is what the service holds: the turn finished.
    assert box == "" and "may still finish" in status
    assert chat == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello."},
    ]


def test_a_request_with_no_answer_in_time_is_said_for_what_it_was(world):
    """Sent, and no answer: what the service did is not known, and each request says what
    that means for it. A decision may have been made, so it is never called not done."""

    def late(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no answer in time", request=request)

    page_ = ui.Page(
        ui.Service(httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(late)))
    )
    status, pending = page_.decide("CONF-1", True, "a-conversation")
    assert ui.MAY_HAVE_BEEN_MADE in status and "Not done" not in status and pending == gr.update()
    line, *rest = page_.refresh("a-conversation")
    assert ui.NO_ANSWER_IN_TIME in line and "message was sent" not in line
    assert all(part == gr.update() for part in rest)
    assert ui.MAY_HAVE_OPENED in page_.start("C000001")[2]


def test_a_decision_the_service_could_not_confirm_is_never_called_not_done(world):
    from test_service import LosesItsFirstAnswer

    _, _, customer_id, line_id, who = world
    roaming = call("set_roaming", line_id=line_id, enabled=True)
    service = create_service(
        model([call("verify_identity", **who), roaming, "Shall I switch it on?"]),
        TwoDocuments(),
        LosesItsFirstAnswer(world[0]),
        KEY,
    )
    shown = ui.Page(ui.Service(TestClient(service)))
    cid = shown.start(customer_id)[0]
    *_, pending = shown.send("switch roaming on", cid, [])
    ((_, confirmation_id),) = pending["choices"]
    status, still = shown.decide(confirmation_id, True, cid)
    assert "not known" in status and "Not done" not in status
    assert [value for _, value in still["choices"]] == [confirmation_id]
    status, after = shown.decide(confirmation_id, True, cid)
    assert "Decided already" in status and "completed" in status and after["choices"] == []


def test_a_service_that_stops_answering_leaves_the_pending_list_alone():
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(refused))
    status, pending = ui.Page(ui.Service(http)).decide("CONF-1", True, "a-conversation")
    assert ui.NO_SERVICE in status and pending == gr.update()
    line, *rest = ui.Page(ui.Service(http)).refresh("a-conversation")
    assert "Not refreshed" in line and all(part == gr.update() for part in rest)


def test_the_page_is_served_on_this_machine_only():
    options = ui.launch_options(7860)
    assert options["server_name"] == "127.0.0.1"
    assert options["share"] is False and options["mcp_server"] is False
    # Every font of the theme is one the package serves, not one fetched from the web.
    fonts = options["theme"]._font + options["theme"]._font_mono
    assert all(isinstance(font, str) or font.stylesheet()["url"] is None for font in fonts)


def test_serving_the_page_sends_nothing_off_this_machine(monkeypatch):
    """Build the page, serve it and load it, with every connection off this machine
    recorded. None may be made."""
    outside: list[object] = []
    connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost"):
            outside.append(address)
            raise OSError("no connection off this machine in this test")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    http = httpx.Client(base_url="http://127.0.0.1:1")
    blocks = ui.build(ui.Service(http))
    assert blocks.analytics_enabled is False
    options = ui.launch_options(0) | {"server_port": None, "prevent_thread_lock": True}
    try:
        blocks.launch(quiet=True, **options)
        served = httpx.get(blocks.local_url, timeout=10)
        theme = httpx.get(blocks.local_url + "theme.css", timeout=10)
        assert served.status_code == theme.status_code == 200
        # A page elsewhere that points a name of its own at this machine is refused.
        rebound = httpx.get(blocks.local_url, headers={"Host": "rebound.example"}, timeout=10)
        assert rebound.status_code == 400
        for text in (served.text, theme.text):
            assert "fonts.googleapis.com" not in text and "fonts.gstatic.com" not in text
        # Gradio's own reporting runs in threads started at build and launch: give them
        # the time they would take to connect.
        time.sleep(3)
    finally:
        blocks.close()
    assert outside == []


def test_the_label_and_the_route_are_shown_with_the_hand_over_made_on_the_label():
    handed = {
        "name": "hand_off",
        "arguments": {"team": "complaints team"},
        "accepted": True,
        "http_status": 200,
        "outcome": "ok",
    }
    turn = {
        "turn": 1,
        "audit": {
            "decision_label": "Handed over by the service, to the team the label gave",
            "ended": "replied",
            "says_it_does_not_have_it": False,
            "flags": [],
            "documents": [],
            "tool_calls": [],
            "label": {"intent": "hand_off", "team": "complaints team", "seconds": 0.81},
            "routed": "handed_off",
            "label_hand_off": handed,
            "timings": {
                "model_calls": 0,
                "first_token_s": None,
                "model_s": 0,
                "label_s": 0.81,
                "turn_s": 0.9,
            },
        },
    }
    page = ui.audit_html(turn)
    assert "<code>hand_off</code> to the complaints team, 0.81 s." in page
    assert ui.ROUTES["handed_off"] in page
    calls = page[page.index("Tool calls") :]
    assert "<td>label</td>" in calls and "<td>200</td>" in calls
    assert "Label: 0.81 s" in page
    # A label that failed says so; a value in it is escaped like any other.
    turn["audit"] |= {
        "label": {
            "intent": "question",
            "team": None,
            "seconds": 0.2,
            "failed": True,
            "error": "<img src=x>",
        },
        "routed": "agent",
        "label_hand_off": None,
    }
    page = ui.audit_html(turn)
    assert "could not be made or read (&lt;img src=x&gt;)" in page and "<img" not in page
    # A turn of a service that labels nothing, or kept before labels, says so.
    for name in ("label", "routed", "label_hand_off"):
        del turn["audit"][name]
    del turn["audit"]["timings"]["label_s"]
    page = ui.audit_html(turn)
    assert "none (the service labels nothing)" in page and "Label: n/a" in page
