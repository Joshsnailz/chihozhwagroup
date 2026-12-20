"""Load on the support app's chat: each simulated customer asks a question in a new chat.

Locust patches networking when it starts, so it runs as its own process and imports
nothing from the project.

    uv run locust -f loadtest/locustfile.py --headless --users 4 --spawn-rate 1 \
        --run-time 5m --host http://127.0.0.1:8770 --csv "$CHIHOZHWA_DATA_DIR/runs/load/users-4"

Locust writes its CSV files where `--csv` says, relative to the folder it is started in, and
knows nothing of the project's data folder, so the path is given in full. The project reads
`CHIHOZHWA_DATA_DIR` from `.env`, which a shell does not: export it first, or write the
folder out.

A chat is anonymous: the customer gives no id, and these questions need no account (an
outage question with a postcode starts the identity check, as the 18 December session
showed, so the outage question names a town; `check_outage` takes only a postcode, so
that question is likely answered with a request for the postcode, not a tool call, and the
mix has no tool-calling turn). Each message is asked in a chat of its own,
so every reply is the first turn of an empty chat and the times at different user counts
compare like with like: in one long chat a decline or an identity question changed every
later reply. Each simulated user draws its questions from its own seeded order
(`SEED` plus the user's number), so each simulated user asks the same questions in the
same order; how the users' messages interleave still depends on timing. Opening a chat
also warms the model (a 1-token request at most every 30 s), which joins the queue being
measured.
Run with `--stop-timeout 300` so that messages in flight at the end are finished and
counted, and leave a gap between runs at different user counts. The
reply to a message arrives as server-sent events (`server.py`, `conversation.py`): `status`
while the agent searches, calls a tool or checks identity; `token` with text the customer
is shown, sent whole once the app's checks have read it (nothing is sent while the model
writes); now and then `reset`, which withdraws whatever text came before it (a reply the
checks turned down, which may have been shown); then `done`, with the reply, or `error`.
Two times are recorded for each message, both from the moment it is sent: the request's,
to the end of the stream, and `reply shown`, to the first `token` after the last `reset`,
which is when the customer first sees text that stays on the screen. Because replies are
no longer streamed word by word, the two are close: `reply shown` is not a time to first
token of the model.

One model serves every chat, one request at a time, so the reply time under load is
mostly time spent waiting in Ollama's queue. That queueing is the thing measured.
"""

import itertools
import random
import time

from locust import HttpUser, between, task

QUESTIONS = [
    "How much is Mobile Plus a month?",
    "Can I use my phone in Spain without paying extra?",
    "What's the fastest broadband I can get in Derby?",
    "How long is the contract on Fibre Essential?",
    "Which has better 4G coverage, Aberdeen or Bristol?",
    "What do you charge per minute to call Germany?",
    "How do I get a replacement SIM?",
    "Is there an outage in Leeds?",
]


SEED = 18
started = itertools.count()


class Customer(HttpUser):
    wait_time = between(5, 15)

    def on_start(self) -> None:
        self.order = random.Random(SEED + next(started))

    def new_chat(self) -> str:
        response = self.client.post("/api/chat/sessions")
        response.raise_for_status()
        return str(response.json()["session_id"])

    @task
    def ask(self) -> None:
        self.session = self.new_chat()
        question = self.order.choice(QUESTIONS)
        sent = time.perf_counter()
        shown: float | None = None
        ended = "no closing event"
        with self.client.post(
            f"/api/chat/sessions/{self.session}/messages",
            json={"text": question},
            name="/api/chat/sessions/[id]/messages",
            timeout=300,
            stream=True,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            for line in response.iter_lines():
                if not line.startswith(b"event: "):
                    continue
                event = line.removeprefix(b"event: ").decode()
                if event == "token" and shown is None:
                    shown = time.perf_counter() - sent
                elif event == "reset":
                    # What was shown is withdrawn: the text that stays comes later.
                    shown = None
                elif event in ("done", "error"):
                    ended = event
                    break
            # Locust times a streamed request to its headers. The reply is over when the
            # stream is, so that is the time kept.
            response.request_meta["response_time"] = (time.perf_counter() - sent) * 1000
            if ended != "done":
                response.failure(f"The stream ended with {ended}.")
        if shown is not None and ended == "done":
            self.environment.events.request.fire(
                request_type="SSE",
                name="reply shown",
                response_time=shown * 1000,
                response_length=0,
                exception=None,
                context={},
            )
