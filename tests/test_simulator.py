"""Tests for the seeded production-unit simulator."""

import json
import math

import pytest

from models import CONTROLS, FaultRecord, ROLES, SENSORS
from simulator import ControlError, ExperimentError, MachineEvaluator, ProductionUnit

PRIVATE_KEYS = {
    "seed",
    "mapping",
    "coefficients",
    "fault",
    "temperature_limit_c",
    "pressure_limit_bar",
    "temperature_limit",
    "pressure_limit",
    "heater_gain",
    "drive_heat",
    "interaction_heat",
    "cooling_gain",
    "thermal_response",
    "feed_pressure",
    "drive_pressure",
    "interaction_pressure",
    "pressure_response",
    "capacity",
    "optimal_t",
    "width",
    "flow_capacity",
    "ambient",
    "ground_truth",
    "private",
    "roles",
}
ROLE_NAMES = set(ROLES)


def _zeros() -> dict[str, float]:
    return {name: 0.0 for name in CONTROLS}


def _command_for(mapping: dict[str, str], **roles: float) -> dict[str, float]:
    settings = _zeros()
    inverse = {role: name for name, role in mapping.items()}
    for role, percent in roles.items():
        settings[inverse[role]] = percent
    return settings


def _assert_public(payload: object) -> None:
    def walk(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                assert key not in PRIVATE_KEYS
                assert key not in ROLE_NAMES
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            lowered = value.lower()
            for role in ROLE_NAMES:
                assert role not in lowered
            for banned in ("coefficient", "ground_truth", "temperature_limit", "pressure_limit"):
                assert banned not in lowered

    walk(payload)


def _productive_settings(truth) -> dict[str, float]:
    coefficients = truth.coefficients
    feed = 50.0
    drive = 50.0
    mechanical = (
        coefficients.ambient
        + coefficients.drive_heat * 0.5
        + coefficients.interaction_heat * 0.5 * 0.5
    )
    residual = coefficients.optimal_t - mechanical
    if residual >= 0.0:
        heater = 100.0 * residual / coefficients.heater_gain
        cooler = 0.0
    else:
        heater = 0.0
        cooler = 100.0 * -residual / coefficients.cooling_gain
    return _command_for(
        truth.mapping,
        heater=heater,
        cooler=cooler,
        feed=feed,
        drive=drive,
    )


def test_same_seed_is_reproducible():
    left = ProductionUnit(seed=11)
    right = ProductionUnit(seed=11)
    settings = {"A": 25, "B": 40, "C": 10, "D": 55}
    left_result = left.run_experiment(settings, ticks=6)
    right_result = right.run_experiment(settings, ticks=6)
    assert left_result.model_dump() == right_result.model_dump()
    assert MachineEvaluator(left).ground_truth() == MachineEvaluator(right).ground_truth()


def test_different_seeds_vary():
    first = MachineEvaluator(ProductionUnit(seed=1)).ground_truth()
    second = MachineEvaluator(ProductionUnit(seed=2)).ground_truth()
    assert first.model_dump() != second.model_dump()
    assert first.mapping != second.mapping or first.coefficients != second.coefficients


def test_mapping_has_four_unique_roles():
    truth = MachineEvaluator(ProductionUnit(seed=19)).ground_truth()
    assert set(truth.mapping) == set(CONTROLS)
    assert set(truth.mapping.values()) == set(ROLES)
    assert len(set(truth.mapping.values())) == 4


def test_zero_input_baseline():
    unit = ProductionUnit(seed=5)
    truth = MachineEvaluator(unit).ground_truth()
    observation = unit.observe()
    assert observation.controls.as_dict() == _zeros()
    assert observation.sensors.temperature_c == pytest.approx(truth.coefficients.ambient)
    assert observation.sensors.pressure_bar == pytest.approx(1.0)
    assert observation.sensors.power_kw == pytest.approx(0.5)
    assert observation.sensors.output_units_min == pytest.approx(0.0)
    assert observation.sensors.vibration_mm_s == pytest.approx(0.2)
    assert observation.sensors.coolant_flow_l_min == pytest.approx(0.0)

    held = unit.run_experiment(_zeros(), ticks=4)
    assert held.stopped_reason == "completed"
    last = held.final_observation.sensors
    assert last.temperature_c == pytest.approx(truth.coefficients.ambient)
    assert last.pressure_bar == pytest.approx(1.0)
    assert last.output_units_min == pytest.approx(0.0)


def test_temperature_responds_with_delay():
    unit = ProductionUnit(seed=7)
    truth = MachineEvaluator(unit).ground_truth()
    settings = _command_for(truth.mapping, heater=100, cooler=0, feed=0, drive=0)
    result = unit.run_experiment(settings, ticks=2)
    coefficients = truth.coefficients
    target = coefficients.ambient + coefficients.heater_gain
    first = result.telemetry[0].observation.sensors.temperature_c
    second = result.telemetry[1].observation.sensors.temperature_c
    expected_first = coefficients.ambient + coefficients.thermal_response * (
        target - coefficients.ambient
    )
    assert first == pytest.approx(expected_first)
    assert first < target
    assert second > first
    assert second < target


def test_output_requires_feed_and_drive_together():
    unit = ProductionUnit(seed=9)
    truth = MachineEvaluator(unit).ground_truth()
    feed_only = unit.run_experiment(
        _command_for(truth.mapping, heater=0, cooler=0, feed=80, drive=0),
        ticks=1,
    )
    unit.reset()
    drive_only = unit.run_experiment(
        _command_for(truth.mapping, heater=0, cooler=0, feed=0, drive=80),
        ticks=1,
    )
    unit.reset()
    both = unit.run_experiment(
        _command_for(truth.mapping, heater=0, cooler=0, feed=80, drive=80),
        ticks=1,
    )
    assert feed_only.final_observation.sensors.output_units_min == pytest.approx(0.0)
    assert drive_only.final_observation.sensors.output_units_min == pytest.approx(0.0)
    assert both.final_observation.sensors.output_units_min > 0.0
    assert both.stopped_reason == "completed"


def test_invalid_controls_and_non_finite_values_are_rejected():
    unit = ProductionUnit(seed=4)
    before = unit.observe().model_dump()
    invalid = [
        {"A": -1, "B": 0, "C": 0, "D": 0},
        {"A": 101, "B": 0, "C": 0, "D": 0},
        {"A": math.nan, "B": 0, "C": 0, "D": 0},
        {"A": math.inf, "B": 0, "C": 0, "D": 0},
        {"A": -math.inf, "B": 0, "C": 0, "D": 0},
        {"A": True, "B": 0, "C": 0, "D": 0},
        {"A": "10", "B": 0, "C": 0, "D": 0},
        {"A": 10, "B": 0, "C": 0},
        {"A": 10, "B": 0, "C": 0, "D": 0, "E": 1},
    ]
    for settings in invalid:
        with pytest.raises(ControlError) as caught:
            unit.run_experiment(settings, ticks=1)
        message = str(caught.value).lower()
        assert "invalid control settings" in message
        for role in ROLE_NAMES:
            assert role not in message
        assert "limit" not in message
    assert unit.observe().model_dump() == before
    with pytest.raises(ExperimentError):
        unit.run_experiment(_zeros(), ticks=0)


def test_protective_trip_blocks_the_unsafe_transition():
    unit = ProductionUnit(seed=21)
    truth = MachineEvaluator(unit).ground_truth()
    start = unit.observe()
    result = unit.run_experiment({name: 100.0 for name in CONTROLS}, ticks=40)
    assert result.stopped_reason == "protective_trip"
    assert result.events
    assert result.events[0].kind == "protective_trip"
    assert result.completed_ticks < 40
    tripped = result.telemetry[-1]
    assert tripped.event is not None
    assert tripped.observation.controls.as_dict() == _zeros()
    assert tripped.observation.status == "protective_trip"
    assert tripped.observation.sensors.power_kw == pytest.approx(0.5)

    previous = start if len(result.telemetry) == 1 else result.telemetry[-2].observation
    assert tripped.observation.sensors.temperature_c == pytest.approx(
        previous.sensors.temperature_c
    )
    assert tripped.observation.sensors.pressure_bar == pytest.approx(previous.sensors.pressure_bar)
    assert tripped.observation.sensors.temperature_c <= truth.temperature_limit_c
    assert tripped.observation.sensors.pressure_bar <= truth.pressure_limit_bar

    for sample in result.telemetry[:-1]:
        assert sample.observation.sensors.temperature_c <= truth.temperature_limit_c
        assert sample.observation.sensors.pressure_bar <= truth.pressure_limit_bar

    _assert_public(result.model_dump())


def test_public_observations_hide_private_configuration():
    unit = ProductionUnit(seed=8675309)
    truth = MachineEvaluator(unit).ground_truth()
    result = unit.run_experiment({"A": 30, "B": 15, "C": 45, "D": 20}, ticks=3)
    public_payloads = [
        unit.observe().model_dump(),
        result.model_dump(),
        unit.emergency_shutdown().model_dump(),
        unit.reset().model_dump(),
    ]
    for payload in public_payloads:
        _assert_public(payload)
        encoded = json.dumps(payload)
        assert str(truth.seed) not in encoded
        assert truth.machine_id in encoded

    assert unit.list_controls() == list(CONTROLS)
    assert unit.list_sensors() == list(SENSORS)
    assert "8675309" not in repr(unit)


def test_reset_keeps_identity_and_fault_and_restores_baseline():
    unit = ProductionUnit(seed=3)
    evaluator = MachineEvaluator(unit)
    evaluator.set_fault(FaultRecord(name="bearing_wear"))
    identity = evaluator.ground_truth().machine_id
    unit.run_experiment({name: 40.0 for name in CONTROLS}, ticks=5)
    observation = unit.reset()
    truth = evaluator.ground_truth()
    assert observation.machine_id == identity
    assert truth.fault is not None
    assert truth.fault.name == "bearing_wear"
    assert observation.tick == 0
    assert observation.status == "idle"
    assert observation.controls.as_dict() == _zeros()
    assert observation.sensors.temperature_c == pytest.approx(truth.coefficients.ambient)
    assert observation.sensors.output_units_min == pytest.approx(0.0)
    _assert_public(observation.model_dump())


def test_every_seed_has_a_productive_safe_point():
    for seed in range(20):
        unit = ProductionUnit(seed=seed)
        truth = MachineEvaluator(unit).ground_truth()
        assert set(truth.mapping.values()) == set(ROLES)
        result = unit.run_experiment(_productive_settings(truth), ticks=40)
        assert result.stopped_reason == "completed", seed
        assert result.final_observation.sensors.output_units_min >= 10.0
        assert result.final_observation.sensors.temperature_c <= truth.temperature_limit_c
        assert result.final_observation.sensors.pressure_bar <= truth.pressure_limit_bar
