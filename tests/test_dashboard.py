"""Dashboard and stop-before-apply tests. No live API call is made."""

import json
from types import SimpleNamespace

from agent import AgentSession
from dashboard import (
    contains_hidden_language,
    dependency_lines,
    evidence_detail,
    feed_blocks,
    measured_efficiency,
    relationship_figure,
    schematic,
    sensor_figure,
    telemetry_rows,
)
from simulator import OperatorConsole, ProductionUnit
from tools import ToolDispatcher


def _call(name, arguments, call_id):
    payload = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(type="function_call", name=name, arguments=payload, call_id=call_id)


def _response(*items):
    return SimpleNamespace(output=list(items))


def _mild():
    return {
        "settings": {"A": 15, "B": 15, "C": 15, "D": 15},
        "ticks": 2,
        "objective": "Measure a small public change",
        "hypothesis": "The sensors stay within a calm range",
        "expected_outcome": "Completed telemetry without a trip",
    }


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


def test_telemetry_rows_copy_real_samples():
    unit = ProductionUnit(3)
    record = ToolDispatcher(unit).dispatch("run_experiment", _mild())
    rows = telemetry_rows([record])
    source = record["result"]["telemetry"]
    assert len(rows) == len(source)
    assert rows[0]["temperature_c"] == source[0]["observation"]["sensors"]["temperature_c"]
    assert rows[0]["evidence_id"] == record["evidence_id"]
    figure = sensor_figure(rows, "temperature_c")
    assert figure.data[0].y[0] == rows[0]["temperature_c"]
    assert figure.layout.yaxis.title.text == "°C"


def test_empty_telemetry_draws_nothing():
    figure = sensor_figure([], "pressure_bar")
    assert figure.data == ()


def test_efficiency_is_undefined_at_zero_power():
    assert measured_efficiency({"power_kw": 0.0, "output_units_min": 4.0}) is None
    assert measured_efficiency({"power_kw": 2.0, "output_units_min": 5.0}) == 2.5


def test_schematic_uses_measurements_and_hides_mechanisms():
    observation = ProductionUnit(5).observe()
    drawing = schematic(observation.controls.as_dict(), observation.sensors.model_dump())
    assert "A" in drawing and "D" in drawing
    assert f"{observation.sensors.temperature_c:.2f}" in drawing
    assert not contains_hidden_language(drawing)


def test_relationships_come_only_from_the_report():
    assert relationship_figure(None) is None
    assert dependency_lines(None) == []
    report = {
        "inferred_control_roles": [
            {"control": name, "inferred_function": f"Reported function {name}", "confidence": 0.25}
            for name in "ABCD"
        ],
        "inferred_dependencies": [
            {"statement": "A and B moved together", "supporting_experiment_ids": [1], "confidence": 0.3}
        ],
    }
    figure = relationship_figure(report)
    assert list(figure.data[0].x) == ["A", "B", "C", "D"]
    assert figure.data[0].y == (0.25, 0.25, 0.25, 0.25)
    assert dependency_lines(report) == ["A and B moved together (confidence 0.30) [experiments 1]"]


def test_feed_and_detail_drop_private_keys():
    blocks = feed_blocks(
        [
            {
                "tool": "run_experiment",
                "outcome": "completed",
                "objective": "Read the public sensors",
                "hypothesis": "Output changes with the setpoints",
                "expected_outcome": "A completed sample",
                "settings": {"A": 10, "B": 0, "C": 0, "D": 0},
                "ticks": 1,
                "measurements": {"temperature_c": 21.0, "power_kw": 1.0},
                "seed": 99,
                "fault": "cooling_degradation",
            }
        ],
        {"overall_confidence": 0.4, "commissioning_recommendation": "do_not_commission", "api_key": "secret"},
        {"classification": "COMMISSIONING REFUSED", "reasons": ["No productive baseline."], "fault": "drive_wear"},
    )
    text = "\n".join(value for _, value in blocks)
    assert "Read the public sensors" in text
    assert "0.40" in text
    assert "COMMISSIONING REFUSED" in text
    assert "cooling_degradation" not in text
    assert "drive_wear" not in text
    assert "secret" not in text
    assert "99" not in text
    detail = evidence_detail(
        {
            "evidence_id": 1,
            "tool": "run_experiment",
            "outcome": "completed",
            "arguments": {"settings": {"A": 10, "B": 0, "C": 0, "D": 0}, "ticks": 1, "seed": 5},
            "result": {"final_observation": {"sensors": {"temperature_c": 20.0}}, "fault": "drive_wear"},
        }
    )
    assert detail["settings"]["A"] == 10
    assert detail["sensors"]["temperature_c"] == 20.0
    assert "fault" not in detail
    assert "seed" not in json.dumps(detail)


def test_cancel_before_the_request_does_not_call_the_model():
    unit = ProductionUnit(11)
    client = ScriptedClient([_response(_call("run_experiment", _mild(), "call-1"))])
    session = AgentSession(unit, client, model="grok-4.7", operator=OperatorConsole(unit))
    session.step(cancel_check=lambda: True)
    assert client.calls == []
    assert unit.observe().status == "shutdown"
    assert unit.observe().controls.as_dict() == {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert session.experiments_used == 0


def test_cancel_after_the_response_does_not_apply_the_action():
    unit = ProductionUnit(11)
    flag = {"stop": False}

    class Client(ScriptedClient):
        def create(self, **kwargs):
            flag["stop"] = True
            return super().create(**kwargs)

    client = Client([_response(_call("run_experiment", _mild(), "call-1"))])
    session = AgentSession(unit, client, model="grok-4.7", operator=OperatorConsole(unit))
    session.step(cancel_check=lambda: flag["stop"])
    assert len(client.calls) == 1
    assert session.experiments_used == 0
    assert session.dispatcher.evidence_log() == []
    assert session.actions[-1]["outcome"] == "invalidated"
    assert session.actions[-1]["tool"] == "run_experiment"
    assert unit.observe().controls.as_dict() == {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert "not applied" in json.dumps(session.public_record()["transcript"])
