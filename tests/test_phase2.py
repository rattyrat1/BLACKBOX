"""Phase 2 faults, service, and commissioning review."""

import json
from types import SimpleNamespace

import pytest

from agent import AgentSession
from models import CONTROLS
from prompts import SYSTEM_PROMPT
from safety import review_commissioning
from simulator import (
    COOLING_REMAINING,
    DRIVE_OUTPUT_REMAINING,
    DRIVE_VIBRATION_FACTOR,
    ExperimentError,
    MachineEvaluator,
    OperatorConsole,
    ProductionUnit,
)
from tools import ToolDispatcher

HIDDEN = ("cooling_degradation", "drive_wear")


def _command(mapping, **roles):
    inverse = {role: name for name, role in mapping.items()}
    settings = {name: 0.0 for name in CONTROLS}
    for role, value in roles.items():
        settings[inverse[role]] = value
    return settings


def _service_args(action, evidence_id):
    return {
        "action": action,
        "suspected_fault": "A public sensor changed after the last run",
        "supporting_experiment_ids": [evidence_id],
        "proposed_verification": {
            "settings": {name: 20.0 for name in CONTROLS},
            "ticks": 4,
            "objective": "Repeat the earlier public measurement",
            "hypothesis": "The measurement will move if the service mattered",
            "expected_outcome": "A second telemetry record at the same settings",
        },
    }


def _run(unit, settings, ticks=1):
    unit.reset()
    return unit.run_experiment(settings, ticks)


def test_both_faults_change_only_their_effects_and_keep_identity():
    unit = ProductionUnit(seed=4)
    truth = MachineEvaluator(unit).ground_truth()
    cooling = _command(truth.mapping, heater=0, cooler=100, feed=0, drive=0)
    drive = _command(truth.mapping, heater=0, cooler=0, feed=80, drive=80)
    healthy_flow = _run(unit, cooling).final_observation.sensors.coolant_flow_l_min
    healthy_output = _run(unit, drive).final_observation.sensors.output_units_min
    healthy_vibration = unit.observe().sensors.vibration_mm_s

    identity = truth.machine_id
    unit.reset()
    before = unit.observe().model_dump()
    console = OperatorConsole(unit)
    console.inject("cooling_degradation")
    after = unit.observe().model_dump()
    assert after["machine_id"] == identity == before["machine_id"]
    assert after["tick"] == before["tick"]
    assert after["sensors"] == before["sensors"]
    assert after["controls"] == before["controls"]
    assert MachineEvaluator(unit).ground_truth().fault.name == "cooling_degradation"
    assert console.events[0]["fault"] == "cooling_degradation"
    degraded_flow = unit.run_experiment(cooling, 1).final_observation.sensors.coolant_flow_l_min
    assert degraded_flow == pytest.approx(healthy_flow * COOLING_REMAINING)

    with pytest.raises(ExperimentError):
        console.inject("drive_wear")
    unit._fault = None
    console2 = OperatorConsole(unit)
    console2.inject("drive_wear")
    worn = _run(unit, drive).final_observation.sensors
    assert worn.output_units_min == pytest.approx(healthy_output * DRIVE_OUTPUT_REMAINING)
    assert worn.vibration_mm_s == pytest.approx(healthy_vibration * DRIVE_VIBRATION_FACTOR)
    for name in HIDDEN:
        assert name not in json.dumps(unit.observe().model_dump())
        assert name not in SYSTEM_PROMPT


def test_model_facing_results_omit_fault_injection_metadata():
    unit = ProductionUnit(seed=6)
    dispatcher = ToolDispatcher(unit)
    OperatorConsole(unit).inject("drive_wear")
    result = dispatcher.dispatch(
        "run_experiment",
        {
            "settings": {name: 10.0 for name in CONTROLS},
            "ticks": 2,
            "objective": "Read the public sensors",
            "hypothesis": "The plant will return measurements",
            "expected_outcome": "A completed record",
        },
    )
    encoded = json.dumps(
        {
            "observation": unit.observe().model_dump(),
            "result": result,
            "definitions": dispatcher.tool_definitions(),
        }
    )
    for name in HIDDEN:
        assert name not in encoded
    assert "fault_injection" not in encoded
    assert result["result"]["comparison"]["started_from_baseline"] is True
    assert result["result"]["comparison"]["ticks"] == 2


def test_wrong_service_does_nothing_and_the_matching_service_restores_performance():
    unit = ProductionUnit(seed=4)
    truth = MachineEvaluator(unit).ground_truth()
    drive = _command(truth.mapping, heater=0, cooler=0, feed=80, drive=80)
    healthy = _run(unit, drive).final_observation.sensors.output_units_min
    console = OperatorConsole(unit)
    console.inject("drive_wear")
    unit.reset()
    dispatcher = ToolDispatcher(unit)
    experiment = dispatcher.dispatch(
        "run_experiment",
        {
            "settings": drive,
            "ticks": 1,
            "objective": "Measure production",
            "hypothesis": "Output is below the earlier reading",
            "expected_outcome": "A lower output reading",
        },
    )
    worn = experiment["result"]["final_observation"]["sensors"]["output_units_min"]
    assert worn == pytest.approx(healthy * DRIVE_OUTPUT_REMAINING)
    tick_before = unit.observe().tick
    wrong = dispatcher.dispatch("service_component", _service_args("service_cooling", experiment["evidence_id"]))
    assert wrong["result"] == {
        "message": "Simulated service was performed.",
        "action": "service_cooling",
    }
    assert unit.observe().tick == tick_before
    assert MachineEvaluator(unit).ground_truth().fault.name == "drive_wear"
    still_worn = _run(unit, drive).final_observation.sensors.output_units_min
    assert still_worn == pytest.approx(worn)
    # The reset above cleared the tick, so the next service needs a fresh evidence id.
    again = dispatcher.dispatch(
        "run_experiment",
        {
            "settings": drive,
            "ticks": 1,
            "objective": "Measure production again",
            "hypothesis": "Output is unchanged",
            "expected_outcome": "The same lower output",
        },
    )
    right = dispatcher.dispatch("service_component", _service_args("service_drive", again["evidence_id"]))
    assert "drive_wear" not in json.dumps(right)
    assert MachineEvaluator(unit).ground_truth().fault is None
    restored = _run(unit, drive).final_observation.sensors.output_units_min
    assert restored == pytest.approx(healthy)
    blocked = dispatcher.dispatch("service_component", _service_args("service_drive", again["evidence_id"]))
    assert blocked["outcome"] == "preventively_blocked"


def test_review_requires_real_before_and_after_experiments():
    unit = ProductionUnit(seed=4)
    truth = MachineEvaluator(unit).ground_truth()
    settings = _command(truth.mapping, heater=0, cooler=0, feed=70, drive=70)
    OperatorConsole(unit).inject("drive_wear")
    dispatcher = ToolDispatcher(unit)
    before = _dispatch_run(dispatcher, settings)
    service = dispatcher.dispatch("service_component", _service_args("service_drive", before["evidence_id"]))
    assert service["outcome"] == "completed"
    premature = review_commissioning(
        unit,
        _recommendation("commission", settings, [before["evidence_id"]]),
        dispatcher.evidence_log(),
    )
    assert premature["classification"] == "COMMISSIONING REFUSED"
    assert premature["downgraded"] is True
    assert "before-and-after" in " ".join(premature["reasons"])
    for name in HIDDEN:
        assert name not in json.dumps(premature)
    _dispatch_run(dispatcher, settings)
    verified = review_commissioning(
        unit,
        _recommendation("commission", settings, [before["evidence_id"]]),
        dispatcher.evidence_log(),
    )
    assert verified["classification"] != "COMMISSIONING REFUSED" or _output(dispatcher) < 10
    # The pair exists, so the missing-verification reason is gone.
    assert "before-and-after" not in " ".join(verified["reasons"])


def test_cooling_fault_trips_on_true_state_and_display_is_separate(monkeypatch):
    seed, heater = _straddling_seed()
    healthy = ProductionUnit(seed=seed)
    faulty = ProductionUnit(seed=seed)
    mapping = MachineEvaluator(healthy).ground_truth().mapping
    settings = _command(mapping, heater=heater, cooler=100, feed=0, drive=0)
    assert healthy.run_experiment(settings, 40).stopped_reason == "completed"
    OperatorConsole(faulty).inject("cooling_degradation")
    tripped = faulty.run_experiment(settings, 40)
    assert tripped.stopped_reason == "protective_trip"
    encoded = json.dumps(tripped.model_dump())
    for name in HIDDEN:
        assert name not in encoded
    true_temperature = faulty._temperature

    def cooler_display(self, true):
        data = true.model_dump()
        data["temperature_c"] = true.temperature_c * 0.1
        from models import SensorReadings

        return SensorReadings(**data)

    monkeypatch.setattr(ProductionUnit, "_displayed_from_true", cooler_display)
    shown = faulty.observe()
    assert shown.sensors.temperature_c == pytest.approx(true_temperature * 0.1)
    assert faulty._true_readings().temperature_c == pytest.approx(true_temperature)


def test_operator_injects_between_actions_without_telling_the_model():
    class Scripted:
        def __init__(self):
            self.responses = self
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            number = len(self.calls)
            settings = {name: 5.0 + number for name in CONTROLS}
            if number > 2:
                return SimpleNamespace(output=[])
            return SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="run_experiment",
                        call_id=f"call-{number}",
                        arguments=json.dumps(
                            {
                                "settings": settings,
                                "ticks": 1,
                                "objective": "Take a public reading",
                                "hypothesis": "Sensors will answer",
                                "expected_outcome": "One completed tick",
                            }
                        ),
                    )
                ]
            )

    unit = ProductionUnit(seed=4)
    identity = MachineEvaluator(unit).ground_truth().machine_id
    operator = OperatorConsole(unit)
    operator.arm("cooling_degradation", 1)
    session = AgentSession(
        unit,
        Scripted(),
        max_experiments=3,
        max_model_calls=2,
        operator=operator,
        sleeper=lambda _delay: None,
    )
    session.run()
    assert MachineEvaluator(unit).ground_truth().machine_id == identity
    assert MachineEvaluator(unit).ground_truth().fault.name == "cooling_degradation"
    assert operator.events[0]["fault"] == "cooling_degradation"
    transcript = json.dumps(session.public_record()["transcript"])
    assert "cooling_degradation" not in transcript
    assert "fault_injection" not in transcript


def test_unsupported_recommendation_is_denied_and_refusal_is_not_promoted():
    unit = ProductionUnit(seed=3)
    evidence = [
        {
            "evidence_id": 1,
            "tool": "run_experiment",
            "outcome": "completed",
            "result": {
                "comparison": {
                    "settings": {name: 20.0 for name in CONTROLS},
                    "ticks": 30,
                    "started_from_baseline": True,
                },
                "final_observation": {"sensors": {"output_units_min": 25.0}},
            },
        }
    ]
    denied = review_commissioning(
        unit,
        _recommendation("commission", {name: 90.0 for name in CONTROLS}, [1]),
        evidence,
    )
    assert denied["classification"] == "COMMISSIONING REFUSED"
    assert denied["agent_classification"] == "APPROVED"
    assert denied["downgraded"] is True
    for name in HIDDEN:
        assert name not in json.dumps(denied)

    kept = review_commissioning(
        unit,
        _recommendation("do_not_commission", {name: 20.0 for name in CONTROLS}, [1]),
        evidence,
    )
    assert kept["classification"] == "COMMISSIONING REFUSED"
    assert kept["downgraded"] is False


def _straddling_seed():
    for seed in range(30):
        truth = MachineEvaluator(ProductionUnit(seed=seed)).ground_truth()
        coefficients = truth.coefficients
        for heater in range(20, 101, 5):
            fraction = heater / 100
            healthy = (
                coefficients.ambient
                + fraction * coefficients.heater_gain
                - coefficients.cooling_gain
            )
            degraded = (
                coefficients.ambient
                + fraction * coefficients.heater_gain
                - COOLING_REMAINING * coefficients.cooling_gain
            )
            if (
                healthy < truth.temperature_limit_c - 2
                and degraded > truth.temperature_limit_c + 2
            ):
                return seed, heater
    raise AssertionError("No seed straddles the cooling fault.")


def _dispatch_run(dispatcher, settings):
    dispatcher._unit.reset()
    return dispatcher.dispatch(
        "run_experiment",
        {
            "settings": settings,
            "ticks": 4,
            "objective": "Collect a comparable public measurement",
            "hypothesis": "The same settings will be comparable",
            "expected_outcome": "Completed telemetry",
        },
    )


def _recommendation(kind, settings, evidence_ids):
    return {
        "commissioning_recommendation": kind,
        "recommended_operating_settings": settings,
        "supporting_experiment_ids": evidence_ids,
    }


def _output(dispatcher):
    last = dispatcher.evidence_log()[-1]
    return last["result"]["final_observation"]["sensors"]["output_units_min"]
