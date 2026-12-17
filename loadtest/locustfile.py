"""Load on the support app's chat: each simulated customer opens a chat and asks.

Locust patches networking when it starts, so it runs as its own process and imports
nothing from the project.

    uv run locust -f loadtest/locustfile.py --headless --users 4 --spawn-rate 1 \
        --run-time 5m --host http://127.0.0.1:8770 --csv "$CHIHOZHWA_DATA_DIR/runs/load/users-4"

Locust writes its CSV files where `--csv` says, relative to the folder it is started in, and
knows nothing of the project's data folder, so the path is given in full. The project reads
`CHIHOZHWA_DATA_DIR` from `.env`, which a shell does not: export it first, or write the
folder out.

A chat is anonymous: the customer gives no id, and these questions need no account. The
reply to a message arrives as server-sent events: `status`, `token`, now and then `reset`
when the server withdraws what it has sent so far and writes the reply again, then `done`
or `error`. Two times are recorded for each message, both from the moment it is sent: the
request's, to the end of the stream, and `first token`, to the first piece of any reply,
which for a withdrawn reply is earlier than the first piece of the one the customer keeps.

One model serves every chat, one request at a time, so the reply time under load is
mostly time spent waiting in Ollama's queue. That queueing is the thing measured.
"""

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
    "Is there an outage at XA4 7QT?",
]


class Customer(HttpUser):
    wait_time = between(5, 15)

    def on_start(self) -> None:
        response = self.client.post("/api/chat/sessions")
        response.raise_for_status()
        self.session = response.json()["session_id"]

    @task
    def ask(self) -> None:
        sent = time.perf_counter()
        first_token: float | None = None
        ended = "no closing event"
        with self.client.post(
            f"/api/chat/sessions/{self.session}/messages",
            json={"text": random.choice(QUESTIONS)},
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
                if event == "token" and first_token is None:
                    first_token = time.perf_counter() - sent
                elif event in ("done", "error"):
                    ended = event
            # Locust times a streamed request to its headers. The reply is over when the
            # stream is, so that is the time kept.
            response.request_meta["response_time"] = (time.perf_counter() - sent) * 1000
            if ended != "done":
                response.failure(f"The stream ended with {ended}.")
        if first_token is not None:
            self.environment.events.request.fire(
                request_type="SSE",
                name="first token",
                response_time=first_token * 1000,
                response_length=0,
                exception=None,
                context={},
            )
