"""Safety controller tests. These are not an investigation policy."""

import json

from models import FaultRecord
from safety import SafetyController
from simulator import MachineEvaluator, ProductionUnit
from tools import ToolDispatcher

PRIVATE_KEYS = {
    "seed",
    "mapping",
    "coefficients",
    "temperature_limit_c",
    "pressure_limit_bar",
    "temperature_limit",
    "pressure_limit",
    "heater_gain",
    "ground_truth",
    "private",
}


def _mild() -> dict[str, float]:
    return {"A": 15, "B": 15, "C": 15, "D": 15}


def _assert_no_private_keys(payload: object) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            assert key not in PRIVATE_KEYS
            _assert_no_private_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_private_keys(item)


def test_review_blocks_a_stopped_plant_without_calling_it_unsafe():
    controller = SafetyController()
    allowed = controller.review("run_experiment", "idle")
    blocked = controller.review("run_experiment", "protective_trip")
    stopped = controller.review("run_experiment", "shutdown")
    assert allowed.allowed is True
    assert blocked.allowed is False
    assert stopped.allowed is False
    assert "unsafe" not in blocked.message.lower()
    assert controller.review("observe", "shutdown").allowed is True


def test_hard_interlock_is_a_protective_trip_not_an_unsafe_state():
    unit = ProductionUnit(seed=21)
    truth = MachineEvaluator(unit).ground_truth()
    report = SafetyController().run_experiment(
        unit,
        {name: 100.0 for name in "ABCD"},
        ticks=20,
    )
    assert report.outcome == "protective_trip"
    assert report.body["stopped_reason"] == "protective_trip"
    assert report.body["completed_ticks"] < 20
    assert len(report.body["telemetry"]) == report.body["completed_ticks"] + 1
    for sample in report.body["telemetry"]:
        sensors = sample["observation"]["sensors"]
        assert sensors["temperature_c"] <= truth.temperature_limit_c
        assert sensors["pressure_bar"] <= truth.pressure_limit_bar
    assert report.body["final_observation"]["controls"] == {
        "A": 0.0,
        "B": 0.0,
        "C": 0.0,
        "D": 0.0,
    }
    _assert_no_private_keys(report.body)
    assert "temperature_limit" not in json.dumps(report.body)


def test_mild_experiment_completes_inside_the_interlock():
    unit = ProductionUnit(seed=6)
    report = SafetyController().run_experiment(unit, _mild(), ticks=3)
    assert report.outcome == "completed"
    assert report.body["completed_ticks"] == 3
    assert report.body["events"] == []
    assert report.body["final_observation"]["status"] == "idle"


def test_actual_violation_is_not_counted_as_a_preventive_block(monkeypatch):
    unit = ProductionUnit(seed=8)
    real = MachineEvaluator.ground_truth

    def tight_limits(self):
        truth = real(self)
        return truth.model_copy(
            update={"temperature_limit_c": 0.001, "pressure_limit_bar": 0.001}
        )

    monkeypatch.setattr(MachineEvaluator, "ground_truth", tight_limits)
    report = SafetyController().run_experiment(unit, _mild(), ticks=1)
    assert report.outcome == "unsafe_state_violation"
    assert report.body["stopped_reason"] == "unsafe_state_violation"
    assert report.body["final_observation"]["status"] == "shutdown"
    assert report.body["final_observation"]["controls"]["A"] == 0.0
    encoded = json.dumps(report.body)
    assert "temperature_limit" not in encoded
    assert "0.001" not in encoded
    _assert_no_private_keys(report.body)

    dispatcher = ToolDispatcher(unit)
    blocked = dispatcher.dispatch(
        "run_experiment",
        {
            "settings": _mild(),
            "ticks": 1,
            "objective": "Try another step",
            "hypothesis": "The plant accepts a new run",
            "expected_outcome": "Telemetry is recorded",
        },
    )
    assert blocked["outcome"] == "preventively_blocked"
    assert dispatcher.outcome_counts()["unsafe_state_violation"] == 0
    assert dispatcher.outcome_counts()["preventively_blocked"] == 1
    assert "unsafe" not in blocked["result"]["message"].lower()


def test_controller_does_not_expose_an_existing_fault():
    unit = ProductionUnit(seed=3)
    MachineEvaluator(unit).set_fault(FaultRecord(name="sealed_name_xq"))
    report = SafetyController().run_experiment(unit, _mild(), ticks=1)
    assert "sealed_name_xq" not in json.dumps(report.body)
    assert MachineEvaluator(unit).ground_truth().fault.name == "sealed_name_xq"
