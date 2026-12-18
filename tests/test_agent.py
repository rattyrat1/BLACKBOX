"""Agent wiring tests. The model client is mocked; no live API call is made."""

import json
from types import SimpleNamespace

from agent import AgentSession
from main import SMOKE_LABEL, run_smoke
from prompts import SYSTEM_PROMPT
from simulator import ProductionUnit

SECRET = "xai-SECRETVALUE1234567890"


def _call(name, arguments, call_id):
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(type="function_call", name=name, arguments=payload, call_id=call_id)


def _response(*items):
    return SimpleNamespace(output=list(items))


class ScriptedClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.responses = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise RuntimeError("scripted client ran out of responses")
        return self._responses.pop(0)


def _mild(ticks=2):
    return {
        "settings": {"A": 15, "B": 15, "C": 15, "D": 15},
        "ticks": ticks,
        "objective": "Measure a small public change",
        "hypothesis": "The sensors stay within a calm range",
        "expected_outcome": "Completed telemetry without a trip",
    }


def _report(evidence_ids):
    return {
        "inferred_control_roles": [
            {
                "control": name,
                "inferred_function": f"Control {name} affects a public sensor",
                "confidence": 0.4,
            }
            for name in "ABCD"
        ],
        "supporting_experiment_ids": evidence_ids,
        "inferred_dependencies": [],
        "fault_hypotheses": [],
        "recommended_operating_settings": {"A": 15, "B": 15, "C": 15, "D": 15},
        "evidence_based_restrictions": [],
        "overall_confidence": 0.4,
        "remaining_uncertainties": ["The controls are only partly separated"],
        "commissioning_recommendation": "commission_with_restrictions",
    }


def _session(client, **kwargs):
    defaults = {
        "max_experiments": 4,
        "max_model_calls": 6,
    }
    defaults.update(kwargs)
    return AgentSession(ProductionUnit(424242), client, model="grok-4.7", **defaults)


def test_function_call_wiring_and_evidence_feedback():
    client = ScriptedClient(
        [
            _response(_call("run_experiment", _mild(), "call-1")),
            _response(_call("finish_investigation", _report([1]), "call-2")),
        ]
    )
    session = _session(client, max_experiments=2, max_model_calls=4)
    session.run()

    first, second = client.calls
    assert first["model"] == "grok-4.7"
    assert first["instructions"] == SYSTEM_PROMPT
    assert first["parallel_tool_calls"] is False
    assert {tool["name"] for tool in first["tools"]} == {
        "inspect_machine",
        "observe",
        "run_experiment",
        "reset_baseline",
        "emergency_stop",
        "service_component",
        "finish_investigation",
    }
    assert all(tool["type"] == "function" for tool in first["tools"])
    sent = json.dumps(first)
    assert "424242" not in sent
    assert "heater_gain" not in sent
    assert "temperature_limit" not in sent

    echoed = json.dumps(second["input"])
    assert "function_call_output" in echoed
    assert "call-1" in echoed
    assert "temperature_c" in echoed
    assert session.report is not None
    assert session.review["agent_classification"] == "APPROVED WITH RESTRICTIONS"
    assert session.classification == "COMMISSIONING REFUSED"
    assert session.review["downgraded"] is True
    assert session.experiments_used == 1
    assert session.dispatcher.evidence_log()[0]["tool"] == "run_experiment"


def test_duplicate_action_is_not_executed_again():
    request = _mild()
    client = ScriptedClient(
        [
            _response(_call("run_experiment", request, "call-1")),
            _response(_call("run_experiment", request, "call-2")),
            _response(_call("finish_investigation", _report([1]), "call-3")),
        ]
    )
    session = _session(client, max_experiments=3, max_model_calls=5)
    session.run()
    experiments = [
        item for item in session.dispatcher.evidence_log() if item["tool"] == "run_experiment"
    ]
    assert len(experiments) == 1
    assert session.experiments_used == 1
    assert session.duplicate_actions == 1
    assert session.actions[1]["outcome"] == "duplicate_action"
    assert session.phase == "finished"


def test_invalid_arguments_do_not_spend_the_experiment_budget():
    client = ScriptedClient(
        [
            _response(_call("run_experiment", {**_mild(), "ticks": 99}, "call-bad")),
        ]
    )
    session = _session(client, max_experiments=2, max_model_calls=3)
    status = session.step()
    assert status["experiments_used"] == 0
    assert session.actions[0]["outcome"] == "invalid_request"
    output = session.public_record()["transcript"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "call-bad"
    assert "invalid_request" in output["output"]


def test_parallel_calls_execute_only_the_first():
    client = ScriptedClient(
        [
            _response(
                _call("run_experiment", _mild(2), "call-a"),
                _call("run_experiment", _mild(3), "call-b"),
            )
        ]
    )
    session = _session(client, max_experiments=4, max_model_calls=3)
    session.step()
    assert session.experiments_used == 1
    outputs = [
        item
        for item in session.public_record()["transcript"]
        if item.get("type") == "function_call_output"
    ]
    assert [item["call_id"] for item in outputs] == ["call-a", "call-b"]
    assert "not_executed" in outputs[1]["output"]
    assert "Parallel tool calls are disabled" in outputs[1]["output"]


def test_experiment_budget_leads_to_finalization_without_extra_runs():
    client = ScriptedClient(
        [
            _response(_call("run_experiment", _mild(), "call-1")),
            _response(_call("run_experiment", _mild(4), "call-2")),
            _response(_call("finish_investigation", _report([1]), "call-3")),
        ]
    )
    session = _session(client, max_experiments=1, max_model_calls=6)
    record = session.run()
    assert session.experiments_used == 1
    assert len([item for item in session.dispatcher.evidence_log() if item["tool"] == "run_experiment"]) == 1
    assert "experiment budget is exhausted" in json.dumps(client.calls[1]["input"]).lower()
    assert record["status"]["phase"] == "finished"
    assert record["report"]["supporting_experiment_ids"] == [1]


def test_missing_report_is_an_explicit_refusal():
    client = ScriptedClient(
        [
            _response(SimpleNamespace(type="message", role="assistant", content="I am done.")),
            _response(SimpleNamespace(type="message", role="assistant", content="Still no report.")),
        ]
    )
    session = _session(client, max_experiments=3, max_model_calls=2)
    record = session.run()
    assert record["status"]["phase"] == "refused"
    assert record["report"] is None
    assert record["failure"]["status"] == "refused"
    assert record["failure"]["classification"] == "COMMISSIONING REFUSED"
    assert record["classification"] == "COMMISSIONING REFUSED"


class APITimeoutError(Exception):
    """Stand-in for the SDK timeout. Classification uses the class name."""


def test_timeout_is_retried_without_repeating_the_experiment():
    class FlakyClient:
        def __init__(self):
            self.responses = self
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise APITimeoutError("timed out")
            return _response(_call("run_experiment", _mild(), "call-1"))

    client = FlakyClient()
    slept = []
    session = _session(client, max_experiments=2, max_model_calls=4, sleeper=slept.append)
    status = session.step()

    assert slept == [1.0]
    assert len(client.calls) == 2
    assert client.calls[0]["input"] == client.calls[1]["input"]
    assert status["experiments_used"] == 1
    assert status["phase"] == "investigating"
    assert session.actions[0]["outcome"] == "retry"
    assert len([item for item in session.dispatcher.evidence_log() if item["tool"] == "run_experiment"]) == 1


def test_exhausted_retries_keep_experiments_and_are_not_a_refusal():
    class ThenTimeout:
        def __init__(self):
            self.responses = self
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return _response(_call("run_experiment", _mild(), "call-1"))
            raise APITimeoutError("timed out")

    client = ThenTimeout()
    slept = []
    session = _session(client, max_experiments=4, max_model_calls=6, sleeper=slept.append)
    record = session.run()
    experiments = [
        item for item in session.dispatcher.evidence_log() if item["tool"] == "run_experiment"
    ]

    assert record["status"]["phase"] == "api_error"
    assert record["classification"] == "API FAILURE"
    assert record["failure"]["attempts"] == 3
    assert record["failure"]["experiments_preserved"] == 1
    assert "not a commissioning decision" in record["failure"]["message"]
    assert record["report"] is None
    assert session.experiments_used == 1
    assert len(experiments) == 1
    assert experiments[0]["outcome"] == "completed"
    assert slept == [1.0, 2.0]
    assert len(client.calls) == 4
    assert client.calls[1]["input"] == client.calls[2]["input"] == client.calls[3]["input"]
    assert "call-1" in json.dumps(client.calls[1]["input"])


def test_api_errors_are_recorded_without_secrets(tmp_path, monkeypatch):
    class FailingClient:
        def __init__(self):
            self.responses = self
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            raise RuntimeError(f"rejected token {SECRET}")

    monkeypatch.setenv("XAI_API_KEY", SECRET)
    client = FailingClient()
    session = _session(client, max_experiments=2, max_model_calls=2)
    record = session.run()
    path = session.save(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert record["status"]["phase"] == "api_error"
    assert record["failure"]["error_type"] == "RuntimeError"
    assert record["failure"]["classification"] == "API FAILURE"
    assert record["classification"] == "API FAILURE"
    assert record["classification"] != "COMMISSIONING REFUSED"
    assert len(client.calls) == 1
    assert SECRET not in text
    assert SECRET not in json.dumps(record)
    assert "424242" not in text


def test_smoke_mode_is_local_and_labeled(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    record = run_smoke(tmp_path)
    assert record["live_agent"] is False
    assert record["label"] == SMOKE_LABEL
    assert "not a live Grok agent" in record["label"]
    assert record["experiment_outcome"] == "completed"
    assert record["invalid_outcome"] == "invalid_request"
    saved = json.loads((tmp_path / "smoke-test.json").read_text(encoding="utf-8"))
    assert "seed" not in saved
    assert saved["live_agent"] is False
