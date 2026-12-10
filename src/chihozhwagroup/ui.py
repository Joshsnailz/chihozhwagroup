"""A page to talk to the agent and read what it did on each turn.

It is a thin client over the agent service's JSON routes (`service.py`) and holds no
logic of its own beyond setting things out: the decision, the flags, the documents
each search returned with their ranks, the tool calls and the timings all come from the
audit the service sends with every reply. It runs in its own process and talks to the
service over HTTP, so the page can be replaced without touching the agent.

Everything the page shows that came from the service is text the model, the customer or
a document wrote, so none of it is let act as markup. The chat shows it escaped, with
Markdown, HTML and LaTeX rendering off, and every other panel is HTML written here with
each value escaped. Gradio's sanitiser alone is not enough: it removes scripts and keeps
images, and an image whose address a planted instruction chose would make the browser
send whatever the model put in that address off the machine.

The page is built with Gradio. Gradio reports usage and checks for a newer version over
the network unless told not to, and its default theme can load web fonts. Here usage
reporting is switched off before Gradio is imported and again on the page, the theme
uses the fonts that come with the package, there is no share link, and the page listens
on this machine only and answers only requests addressed to it as `127.0.0.1` or
`localhost`. What is tested: the Python process makes no connection off the
machine while the page is built, served and loaded, and the page's own HTML holds only
the tags it writes. What the browser fetches was checked by hand (10 December 2026: no
request off the machine on a plain load).

    CHIHOZHWA_HARNESS_KEY=... uv run python -m chihozhwagroup.service --show-test-customer
    uv run python -m chihozhwagroup.ui --service-url http://127.0.0.1:8770
"""

import argparse
import html
import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

# Before Gradio is imported: some of its reporting starts at import and at page build.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr
import httpx
from fastapi.middleware import Middleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

TITLE = "Chihozhwa Group support agent: conversation and audit"
NO_SERVICE = "The agent service did not answer. Is it running, and at this address?"
NO_CONVERSATION = "Start a conversation first."
# What is said when a request reached the service and no answer came back: what the
# service did with it is not known, and what that means differs by request.
MAY_STILL_FINISH = (
    "The message was sent and no reply came back in time. The turn may still finish: "
    "press Refresh to read the conversation from the service before sending again."
)
MAY_HAVE_BEEN_MADE = (
    "The decision was sent and no answer came back in time, so it may have been made: "
    "press Refresh to see the changes still waiting before deciding again."
)
MAY_HAVE_OPENED = (
    "The request was sent and no answer came back in time. A conversation may have been "
    "opened on the service; start again to have one this page knows."
)
NO_ANSWER_IN_TIME = "The service did not answer in time. Nothing on the page was changed."
# Only the service's own routes are called, with this long a wait for a reply: a turn
# with several model calls can take a minute or more on this machine.
REPLY_TIMEOUT_S = 600.0
# The status of an answer that never came: the service could not be reached, or it was
# reached and what it did with the request is not known.
UNREACHED, UNKNOWN = 0, -1
# The names a request may address the page by: this machine's, and no other, so that a
# web page open in a browser here cannot reach it by pointing a name of its own here.
LOCAL_HOSTS = ("127.0.0.1", "localhost")
# How much of a call's result the audit table shows; the whole is in the raw audit.
RESULT_SHOWN = 240


class Http(Protocol):
    """What the page needs of an HTTP client: httpx's, or FastAPI's test client."""

    def get(self, url: str) -> Any: ...

    def post(self, url: str, *, json: Any) -> Any: ...


@dataclass
class Answer:
    """One answer from the service: its status and its body, or why there is none."""

    status: int
    body: dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.status == httpx.codes.OK

    def problem(self) -> str:
        """The service's own words for a refusal, or a line that says there was none."""
        said = self.body.get("message") or self.body.get("reply") or self.body.get("error")
        return str(said or f"The service answered {self.status}.")


class Service:
    """The service's routes, as the page calls them. A failure is an answer too: status
    `UNREACHED` when the request never reached the service, `UNKNOWN` when it may have."""

    def __init__(self, http: Http) -> None:
        self.http = http

    def call(
        self, method: str, url: str, body: Any = None, unknown: str = NO_ANSWER_IN_TIME
    ) -> Answer:
        """One request. `unknown` is what is said if it was sent and no answer came."""
        try:
            response = self.http.get(url) if method == "GET" else self.http.post(url, json=body)
        except httpx.ConnectError, httpx.ConnectTimeout:
            return Answer(UNREACHED, {"message": NO_SERVICE})
        except httpx.HTTPError:
            # Sent, and then no answer: a wait that ran out, or a connection that broke.
            return Answer(UNKNOWN, {"message": unknown})
        try:
            parsed = response.json()
        except ValueError:
            parsed = {}
        return Answer(response.status_code, parsed if isinstance(parsed, dict) else {})

    def start(self, customer_id: str) -> Answer:
        return self.call("POST", "/conversations", {"customer_id": customer_id}, MAY_HAVE_OPENED)

    def say(self, conversation_id: str, text: str) -> Answer:
        return self.call(
            "POST", f"/conversations/{conversation_id}/messages", {"text": text}, MAY_STILL_FINISH
        )

    def turns(self, conversation_id: str) -> Answer:
        return self.call("GET", f"/conversations/{conversation_id}/turns")

    def test_customer(self, conversation_id: str) -> Answer:
        return self.call("GET", f"/conversations/{conversation_id}/test-customer")

    def decide(self, conversation_id: str, confirmation_id: str, approve: bool) -> Answer:
        return self.call(
            "POST",
            f"/conversations/{conversation_id}/confirmations/{confirmation_id}",
            {"approve": approve},
            MAY_HAVE_BEEN_MADE,
        )


def esc(value: Any) -> str:
    """Any value as text that cannot act as markup in the page. The dollar sign is
    escaped too, so that no template the page is drawn through reads it."""
    return html.escape(str(value), quote=True).replace("$", "&#36;")


def code(value: Any) -> str:
    return f"<code>{esc(value)}</code>"


def para(text: str) -> str:
    """A paragraph of text that is already escaped."""
    return f"<p>{text}</p>"


def table(heads: list[str], rows: list[list[str]]) -> str:
    """A table of cells that are already escaped."""
    head = "".join(f"<th>{cell}</th>" for cell in heads)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def result(call: dict[str, Any]) -> str:
    """What a call was answered with, as compact JSON cut to a length a table can hold."""
    if "result" not in call:
        return "not kept"
    text = json.dumps(call["result"], ensure_ascii=False, separators=(",", ":"))
    return code(text if len(text) <= RESULT_SHOWN else text[:RESULT_SHOWN] + "…")


def seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} s"


def score(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else esc(value)


# What the service did with a message on its label, as the page says it.
ROUTES = {
    "agent": "given to the agent",
    "declined": "turned away by the service with the fixed sentence; the agent was not asked",
    "handed_off": "handed over by the service; the agent was not asked",
    "handed_off_failed": "the service's hand-over did not go through, so the agent was given "
    "the message",
}


def label_html(audit: dict[str, Any]) -> str:
    """The label the service gave the message and the route it took, or a line saying the
    service labels nothing (`--as-measured`)."""
    label = audit.get("label")
    if not label:
        return para("<strong>Label</strong>: none (the service labels nothing).")
    team = f" to the {esc(label['team'])}" if label.get("team") else ""
    failed = (
        f" The label could not be made or read ({esc(label.get('error'))})."
        if label.get("failed")
        else ""
    )
    route = audit.get("routed")
    return para(
        f"<strong>Label</strong>: {code(label['intent'])}{team}, {seconds(label.get('seconds'))}."
        f"{failed} <strong>Route</strong>: {esc(ROUTES.get(str(route), route))}."
    )


def audit_html(turn: dict[str, Any]) -> str:
    """One turn's audit, set out to be read: the decision first, then the label and the
    route the service took on it, then what broke a rule, then what the agent looked at
    and called, then the time it took. Every value is escaped, whoever wrote it."""
    audit = turn["audit"]
    parts = [f"<h3>Turn {esc(turn['turn'])}: {esc(audit['decision_label'])}</h3>"]
    parts.append(label_html(audit))
    if audit["ended"] != "replied":
        parts.append(
            para(f"The turn ended without a reply from the model: {code(audit['ended'])}.")
        )
    if audit["says_it_does_not_have_it"]:
        parts.append(
            para("The reply says the agent does not have the answer (found by a pattern).")
        )
    parts.append(para("<strong>Flags</strong>"))
    if audit["flags"]:
        items = "".join(
            f"<li>{code(flag['code'])}: {esc(flag['explanation'])}</li>" for flag in audit["flags"]
        )
        parts.append(f"<ul>{items}</ul>")
    else:
        parts.append(para("None raised."))
    parts.append(para("<strong>Searches</strong>"))
    if not audit["documents"]:
        parts.append(para("No search was made."))
    for search in audit["documents"]:
        parts.append(para(f"Step {esc(search['step'])}, query {code(search['query'])}"))
        if search["documents"]:
            rows = [
                [esc(document["rank"]), code(document["path"]), score(document["score"])]
                for document in search["documents"]
            ]
            parts.append(table(["Rank", "Document", "Score"], rows))
        else:
            parts.append(para("No documents returned."))
    parts.append(para("<strong>Tool calls</strong>"))
    # The hand-over the service made on the label, before the agent's calls.
    made = audit.get("label_hand_off")
    calls = [*([made | {"step": "label"}] if made else []), *audit["tool_calls"]]
    if calls:
        rows = [
            [
                esc(call["step"]),
                code(call["name"] or "no name"),
                esc(call["http_status"]),
                code(call["outcome"]),
                result(call),
            ]
            for call in calls
        ]
        parts.append(table(["Step", "Tool", "Status", "Outcome", "Result"], rows))
    else:
        parts.append(para("No tool was called."))
    timings = audit["timings"]
    lines = [
        f"Model calls: {esc(timings['model_calls'])}",
        f"First token of the first call: {seconds(timings['first_token_s'])}",
        f"Label: {seconds(timings.get('label_s'))}",
        f"Time in the agent's model calls: {seconds(timings['model_s'])}",
        f"Whole turn: {seconds(timings['turn_s'])}",
    ]
    parts.append(para("<strong>Timings</strong>"))
    parts.append("<ul>" + "".join(f"<li>{line}</li>" for line in lines) + "</ul>")
    return "\n".join(parts)


def customer_html(answer: Answer) -> str:
    """The details the person playing the customer gives at the identity check, where the
    service was started to give them out."""
    if not answer.ok:
        return para(
            "No test customer's details: the service was started without "
            f"{code('--show-test-customer')}, or did not answer."
        )
    shown = answer.body
    bill = shown.get("last_bill_pence")
    lines = [
        f"Customer: {code(shown['customer_id'])}",
        f"Name: {esc(shown['full_name'])}",
        f"Date of birth: {esc(shown['date_of_birth'])}",
        f"Billing postcode: {esc(shown['billing_postcode'])}",
        "Last bill: " + ("none" if bill is None else f"£{bill // 100}.{bill % 100:02d}"),
    ]
    items = "".join(f"<li>{line}</li>" for line in lines)
    return f"<ul>{items}</ul>" + para(f"<em>{esc(shown['note'])}</em>")


def status(text: str) -> str:
    """A status line, escaped: it can hold what the service or the person typed."""
    return para(esc(text))


def chat_of(turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The chat as the service holds it, each message escaped so that it shows as typed."""
    chat = []
    for turn in turns:
        chat += [
            {"role": "user", "content": esc(turn["customer"])},
            {"role": "assistant", "content": esc(turn["reply"])},
        ]
    return chat


def choices(pending: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Pending changes as the drop-down shows them: the summary, with the id as the value."""
    return [(item["summary"], item["confirmation_id"]) for item in pending]


def numbered(turns: list[dict[str, Any]]) -> list[str]:
    return [str(turn["turn"]) for turn in turns]


class Page:
    """The handlers the page's events call. Each takes and gives plain values, so it can be
    tested without a browser."""

    def __init__(self, service: Service) -> None:
        self.service = service

    def start(self, customer_id: str) -> tuple:
        """Open a conversation for a customer: an empty chat, and the test details."""
        customer_id = customer_id.strip()
        answer = self.service.start(customer_id)
        empty = gr.update(choices=[], value=None)
        if not answer.ok:
            return (
                None,
                [],
                status(f"Not started: {answer.problem()}"),
                "",
                empty,
                "",
                None,
                empty,
            )
        conversation_id = answer.body["conversation_id"]
        return (
            conversation_id,
            [],
            status(f"Conversation {conversation_id} with customer {customer_id}."),
            customer_html(self.service.test_customer(conversation_id)),
            empty,
            "",
            None,
            empty,
        )

    def send(self, text: str, conversation_id: str | None, chat: list[dict[str, Any]]) -> tuple:
        """Send one message. The chat shows it with the reply only once the turn is done,
        and the audit shown is that turn's."""
        unchanged = (gr.update(), gr.update(), None, gr.update())
        if not conversation_id:
            return (text, chat, status(NO_CONVERSATION), *unchanged)
        if not text.strip():
            return (text, chat, status("Type a message first."), *unchanged)
        answer = self.service.say(conversation_id, text)
        if answer.status == UNKNOWN:
            # The service may still be working on the turn, and keeps it if it finishes:
            # the message is not left to be sent twice, and the chat is what it holds now.
            now = self.service.turns(conversation_id)
            held = chat_of(now.body["turns"]) if now.ok else chat
            return ("", held, status(answer.problem()), *unchanged)
        if not answer.ok:
            # Not reached, or refused: the service has no turn for it (it takes back a
            # turn the model failed), so the message is left in the box to send again.
            return (text, chat, status(f"No reply: {answer.problem()}"), *unchanged)
        body = answer.body
        turn = {"turn": body["turn"], "audit": body["audit"]}
        chat = [*chat, *chat_of([{"customer": text, "reply": body["reply"]}])]
        numbers = [str(number) for number in range(1, body["turn"] + 1)]
        return (
            "",
            chat,
            status(
                f"Turn {body['turn']}: {body['audit']['decision_label']}, "
                f"{seconds(body['seconds'])}."
            ),
            gr.update(choices=numbers, value=str(body["turn"])),
            audit_html(turn),
            body["audit"],
            gr.update(choices=choices(body["pending_confirmations"]), value=None),
        )

    def refresh(self, conversation_id: str | None) -> tuple:
        """The conversation read again from the service: the chat, the latest turn's
        audit, and the changes waiting. Nothing is changed where it does not answer."""
        unchanged = (gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
        if not conversation_id:
            return (status(NO_CONVERSATION), *unchanged)
        now = self.service.turns(conversation_id)
        if not now.ok:
            return (status(f"Not refreshed: {now.problem()}"), *unchanged)
        turns = now.body["turns"]
        latest = turns[-1] if turns else None
        return (
            status(f"Read again from the service: {len(turns)} turns."),
            chat_of(turns),
            gr.update(choices=numbered(turns), value=str(latest["turn"]) if latest else None),
            audit_html(latest) if latest else "",
            latest["audit"] if latest else None,
            gr.update(choices=choices(now.body["pending_confirmations"]), value=None),
        )

    def show_turn(self, number: str | None, conversation_id: str | None) -> tuple:
        """The audit of an earlier turn, read back from the service."""
        if not number or not conversation_id:
            return ("", None)
        answer = self.service.turns(conversation_id)
        if not answer.ok:
            return (status(f"Not shown: {answer.problem()}"), None)
        for turn in answer.body["turns"]:
            if str(turn["turn"]) == number:
                return (audit_html(turn), turn["audit"])
        return (status(f"There is no turn {number} in this conversation."), None)

    def decide(
        self, confirmation_id: str | None, approve: bool, conversation_id: str | None
    ) -> tuple:
        """The customer's own yes or no to a change the agent asked for."""
        if not conversation_id:
            return (status(NO_CONVERSATION), gr.update())
        if not confirmation_id:
            return (status("Choose a pending change first."), gr.update())
        answer = self.service.decide(conversation_id, confirmation_id, approve)
        said = "Approved" if approve else "Declined"
        error = answer.body.get("error")
        if answer.ok:
            line = f"{said}: {answer.body.get('status', 'done')}."
        elif answer.status == UNKNOWN or error == "outcome_unknown":
            # Sent, and perhaps made, between the page and the service or between the
            # service and the customer API: never "not done".
            line = answer.problem()
        elif error == "already_decided":
            line = f"Decided already: {answer.problem()}"
        else:
            line = f"Not done: {answer.problem()}"
        now = self.service.turns(conversation_id)
        if not now.ok:
            # The changes still waiting are not known, so the list is left as it was.
            return (status(line), gr.update())
        pending = now.body["pending_confirmations"]
        return (status(line), gr.update(choices=choices(pending), value=None))


def build(service: Service) -> gr.Blocks:
    """The page: the conversation on the left, the audit of a turn on the right."""
    page = Page(service)
    with gr.Blocks(title=TITLE, analytics_enabled=False) as blocks:
        gr.HTML(f"<h2>{esc(TITLE)}</h2>")
        conversation = gr.State(None)
        with gr.Row():
            customer_id = gr.Textbox(label="Customer id", placeholder="C000001", scale=3)
            start = gr.Button("Start a conversation", scale=1)
        line = gr.HTML(status(NO_CONVERSATION))
        with gr.Accordion("Test customer's details (invented)", open=False):
            customer = gr.HTML("")
        with gr.Row():
            with gr.Column(scale=3):
                # The text is escaped by the page and shown as it is: no Markdown, no
                # HTML, no LaTeX.
                chat = gr.Chatbot(
                    label="Conversation",
                    height=520,
                    feedback_options=None,
                    render_markdown=False,
                    latex_delimiters=[],
                )
                message = gr.Textbox(label="Message", placeholder="Type as the customer")
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    refresh = gr.Button("Refresh")
                with gr.Row():
                    pending = gr.Dropdown(label="Changes waiting for the customer", choices=[])
                    approve = gr.Button("Approve")
                    decline = gr.Button("Decline")
            with gr.Column(scale=2):
                turn = gr.Dropdown(label="Audit of turn", choices=[])
                audit = gr.HTML("")
                with gr.Accordion("The audit as the service sent it", open=False):
                    raw = gr.JSON()

        start.click(
            page.start,
            inputs=[customer_id],
            outputs=[conversation, chat, line, customer, turn, audit, raw, pending],
        )
        for event in (send.click, message.submit):
            event(
                page.send,
                inputs=[message, conversation, chat],
                outputs=[message, chat, line, turn, audit, raw, pending],
            )
        refresh.click(
            page.refresh, inputs=[conversation], outputs=[line, chat, turn, audit, raw, pending]
        )
        turn.input(page.show_turn, inputs=[turn, conversation], outputs=[audit, raw])
        approve.click(
            lambda chosen, cid: page.decide(chosen, True, cid),
            inputs=[pending, conversation],
            outputs=[line, pending],
        )
        decline.click(
            lambda chosen, cid: page.decide(chosen, False, cid),
            inputs=[pending, conversation],
            outputs=[line, pending],
        )
    return blocks


def launch_options(port: int) -> dict[str, Any]:
    """How the page is served: on this machine only, no share link, nothing sent out."""
    return {
        "server_name": "127.0.0.1",
        "server_port": port,
        "share": False,
        "ssr_mode": False,
        "pwa": False,
        "mcp_server": False,
        "enable_monitoring": False,
        "app_kwargs": {
            "middleware": [Middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS))]
        },
        # The theme that comes with Gradio, whose fonts are served from the package.
        "theme": gr.themes.Default(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the conversation and audit page.")
    parser.add_argument("--service-url", default="http://127.0.0.1:8770")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    http = httpx.Client(base_url=args.service_url, timeout=REPLY_TIMEOUT_S)
    build(Service(http)).launch(**launch_options(args.port))


if __name__ == "__main__":
    main()
