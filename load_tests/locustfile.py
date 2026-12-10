"""Locust workload for Section 8 load testing.

Sends realistic insurance-policy questions (plus a small share of out-of-scope
questions that should abstain) to POST /query on the Nginx entrypoint.

    locust -f load_tests/locustfile.py --host http://localhost:8000
"""
import random
import uuid

from locust import HttpUser, between, task

ANSWERABLE = [
    "What risks are covered under the motor insurance policy?",
    "Does motor insurance cover flood damage?",
    "What is the depreciation clause in the motor policy?",
    "What deductible applies to earthquake claims under home insurance?",
    "Does home insurance cover burglary and house breaking?",
    "What does the riot and strike endorsement cover in the home policy?",
    "What is covered under the domestic air travel policy for flight delay?",
    "Is checked-in baggage loss covered by domestic air travel insurance?",
    "What is the maximum age limit for the domestic air travel policy?",
    "Does international travel insurance cover medical expenses abroad?",
    "How is trip cancellation reimbursed under international travel insurance?",
    "Is loss of passport covered under the international travel policy?",
    "What is the waiting period to report an accident under the personal accident policy?",
    "What benefits are paid for permanent total disablement under personal accident insurance?",
    "What are the general exclusions of the international travel policy?",
    "How can a policyholder file a complaint about a claim?",
    "What happens if the premium is not paid under the home insurance policy?",
    "Who is an authorised driver under the motor policy?",
]

OUT_OF_SCOPE = [
    "What is the price of Bitcoin today?",
    "Does travel insurance cover damage to a spacecraft?",
    "Who won the FIFA World Cup in 2022?",
]


class RagUser(HttpUser):
    # Short think time: each simulated user sends roughly 1 request per second.
    wait_time = between(0.5, 1.5)

    @task(9)
    def ask_policy_question(self):
        self._query(random.choice(ANSWERABLE), "/query [policy]")

    @task(1)
    def ask_out_of_scope(self):
        self._query(random.choice(OUT_OF_SCOPE), "/query [out-of-scope]")

    def _query(self, question: str, name: str):
        with self.client.post(
            "/query",
            json={"query": question, "top_k": 5},
            headers={"X-Request-ID": f"locust-{uuid.uuid4()}"},
            name=name,
            timeout=120,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                body = resp.json()
            except ValueError:
                resp.failure("invalid JSON")
                return
            if "answer" not in body or "retrieved_contexts" not in body:
                resp.failure("response missing QueryResponse fields")
            else:
                resp.success()
