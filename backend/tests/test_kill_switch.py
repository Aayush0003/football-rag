"""The budget kill switch in deploy/gcp/kill_switch (loaded from its file; no Google libraries)."""

import base64
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "deploy" / "gcp" / "kill_switch" / "main.py"
spec = importlib.util.spec_from_file_location("kill_switch_main", PATH)
ks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ks)


class FakeRunClient:
    def __init__(self, members):
        self.policy = SimpleNamespace(
            bindings=[
                SimpleNamespace(role="roles/run.invoker", members=list(members)),
                SimpleNamespace(role="roles/run.admin", members=["serviceAccount:x"]),
            ]
        )
        self.set_calls = 0

    def get_iam_policy(self, request):
        return self.policy

    def set_iam_policy(self, request):
        self.set_calls += 1
        self.policy = request["policy"]


def event(cost, budget):
    data = base64.b64encode(json.dumps({"costAmount": cost, "budgetAmount": budget}).encode())
    return SimpleNamespace(data={"message": {"data": data}})


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("PROJECT_ID", "p")
    monkeypatch.setenv("REGION", "us-central1")
    monkeypatch.setenv("SERVICE", "football-rag-api")


@pytest.mark.parametrize(
    ("cost", "budget", "expected"),
    [(0.5, 10, False), (9.99, 10, False), (10, 10, True), (12.3, 10, True), (5, 0, False)],
)
def test_over_budget(cost, budget, expected):
    assert ks.over_budget({"costAmount": cost, "budgetAmount": budget}) is expected


def test_under_budget_changes_nothing():
    client = FakeRunClient(["allUsers"])
    assert ks.on_budget_alert(event(3.0, 10), client=client) == "ok"
    assert client.set_calls == 0


def test_over_budget_makes_the_service_private():
    client = FakeRunClient(["allUsers", "serviceAccount:kill"])
    assert ks.on_budget_alert(event(10.5, 10), client=client) == "closed"
    invoker = client.policy.bindings[0]
    assert invoker.members == ["serviceAccount:kill"]
    assert client.policy.bindings[1].members == ["serviceAccount:x"]  # other roles untouched
    assert client.set_calls == 1


def test_already_private_is_left_alone():
    client = FakeRunClient(["serviceAccount:kill"])
    assert ks.on_budget_alert(event(11, 10), client=client) == "already_closed"
    assert client.set_calls == 0
