"""Load on the agent service: each simulated customer opens a conversation and asks.

Locust patches networking when it starts, so it runs as its own process and imports
nothing from the project.

    uv run locust -f loadtest/locustfile.py --headless --users 4 --spawn-rate 1 \
        --run-time 5m --host http://127.0.0.1:8770 --csv data/runs/load/users-4

One model serves every conversation, one request at a time, so the reply time under
load is mostly time spent waiting in Ollama's queue. That queueing is the thing measured.
"""

import random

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
        number = random.randint(1, 10000)
        response = self.client.post("/conversations", json={"customer_id": f"C{number:06d}"})
        self.conversation = response.json()["conversation_id"]

    @task
    def ask(self) -> None:
        with self.client.post(
            f"/conversations/{self.conversation}/messages",
            json={"text": random.choice(QUESTIONS)},
            name="/conversations/[id]/messages",
            timeout=300,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif response.json()["ended"] != "replied":
                response.failure(response.json()["ended"])
