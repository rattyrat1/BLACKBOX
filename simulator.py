"""Deterministic seeded production-unit simulator.

Public methods expose anonymous controls and sensor readings only.
MachineEvaluator is the evaluator-facing ground-truth interface and is
not an agent tool.
"""

from __future__ import annotations

import math
import random
from typing import Mapping

from models import (
    CONTROLS,
    ROLES,
    SENSORS,
    Coefficients,
    ControlSettings,
    ExperimentResult,
    FaultRecord,
    GroundTruth,
    PrivateConfiguration,
    ProtectiveTripEvent,
    PublicObservation,
    SensorReadings,
    TelemetrySample,
)

MAX_TICKS = 500
SAMPLE_PERIOD_S = 1.0
FAULTS = ("cooling_degradation", "drive_wear")
COOLING_REMAINING = 0.35
DRIVE_OUTPUT_REMAINING = 0.60
DRIVE_VIBRATION_FACTOR = 2.5
WARNING_FRACTION = 0.90
WARNING_MESSAGE = "Operating warning. Readings are near a protective boundary."

_BASE_COEFFICIENTS = {
    "ambient": 22.0,
    "heater_gain": 85.0,
    "drive_heat": 22.0,
    "interaction_heat": 15.0,
    "cooling_gain": 65.0,
    "thermal_response": 0.25,
    "feed_pressure": 4.0,
    "drive_pressure": 2.0,
    "interaction_pressure": 3.0,
    "pressure_response": 0.35,
    "capacity": 100.0,
    "optimal_t": 65.0,
    "width": 22.0,
    "flow_capacity": 40.0,
}


class ControlError(ValueError):
    """Invalid anonymous control command."""


class ExperimentError(ValueError):
    """Invalid public experiment request."""


class ProductionUnit:
    """One anonymous industrial production unit."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ExperimentError("Invalid machine seed.")
        self._private = _build_configuration(seed)
        self._fault: FaultRecord | None = None
        self._temperature = self._private.coefficients.ambient
        self._pressure = 1.0
        self._controls = {name: 0.0 for name in CONTROLS}
        self._tick = 0
        self._status = "idle"

    def __repr__(self) -> str:
        return f"ProductionUnit(machine_id={self._private.machine_id!r})"

    def list_controls(self) -> list[str]:
        return list(CONTROLS)

    def list_sensors(self) -> list[str]:
        return list(SENSORS)

    def observe(self) -> PublicObservation:
        return self._observation()

    def run_experiment(
        self,
        settings: Mapping[str, float],
        ticks: int,
    ) -> ExperimentResult:
        command = _validate_settings(settings)
        steps = _validate_ticks(ticks)
        samples: list[TelemetrySample] = []
        events: list[ProtectiveTripEvent] = []
        stopped = "completed"
        applied = 0

        for _ in range(steps):
            candidate = self._candidate(command)
            if self._breaches(candidate):
                self._controls = {name: 0.0 for name in CONTROLS}
                self._status = "protective_trip"
                self._tick += 1
                event = ProtectiveTripEvent(tick=self._tick, t_s=self._timestamp())
                events.append(event)
                samples.append(
                    TelemetrySample(
                        tick=self._tick,
                        t_s=self._timestamp(),
                        observation=self._observation(),
                        event=event,
                    )
                )
                stopped = "protective_trip"
                break

            self._temperature = candidate.temperature_c
            self._pressure = candidate.pressure_bar
            self._controls = dict(command)
            self._status = "running"
            self._tick += 1
            applied += 1
            samples.append(
                TelemetrySample(
                    tick=self._tick,
                    t_s=self._timestamp(),
                    observation=self._observation(),
                    event=None,
                    warning=self._warning_message(candidate),
                )
            )

        if stopped == "completed":
            self._status = "idle"

        return ExperimentResult(
            machine_id=self._private.machine_id,
            telemetry=samples,
            events=events,
            completed_ticks=applied,
            stopped_reason=stopped,
            final_observation=self._observation(),
        )

    def reset(self) -> PublicObservation:
        """Return the plant to baseline. Identity and fault are kept."""
        self._temperature = self._private.coefficients.ambient
        self._pressure = 1.0
        self._controls = {name: 0.0 for name in CONTROLS}
        self._tick = 0
        self._status = "idle"
        return self._observation()

    def emergency_shutdown(self) -> PublicObservation:
        """Zero the controls immediately and leave the thermal state as it is."""
        self._controls = {name: 0.0 for name in CONTROLS}
        self._status = "shutdown"
        return self._observation()

    def service_component(self, action: str) -> None:
        """Restore a component only when it is the active fault. State is otherwise unchanged."""
        if action not in {"service_cooling", "service_drive"}:
            raise ExperimentError("Invalid service action.")
        if self._fault is None:
            return
        if action == "service_cooling" and self._fault.name == "cooling_degradation":
            self._fault = None
        elif action == "service_drive" and self._fault.name == "drive_wear":
            self._fault = None

    def _timestamp(self) -> float:
        return self._tick * SAMPLE_PERIOD_S

    def _roles(self, command: Mapping[str, float]) -> dict[str, float]:
        values = {role: 0.0 for role in ROLES}
        for name, raw in command.items():
            values[self._private.mapping[name]] = raw / 100.0
        return values

    def _candidate(self, command: Mapping[str, float]) -> SensorReadings:
        """True next state. Faults change cooling or drive behavior before the interlock."""
        role = self._roles(command)
        coefficients = self._private.coefficients
        heater = role["heater"]
        cooler = role["cooler"]
        feed = role["feed"]
        drive = role["drive"]
        cooling_gain, _flow, _output_scale, _vibration_scale = self._fault_scales(
            coefficients.cooling_gain
        )

        temperature_target = (
            coefficients.ambient
            + coefficients.heater_gain * heater
            + coefficients.drive_heat * drive
            + coefficients.interaction_heat * feed * drive
            - cooling_gain * cooler
        )
        temperature = self._temperature + coefficients.thermal_response * (
            temperature_target - self._temperature
        )
        temperature = max(temperature, coefficients.ambient)

        pressure_target = (
            1.0
            + coefficients.feed_pressure * feed
            + coefficients.drive_pressure * drive
            + coefficients.interaction_pressure * feed * drive
        )
        pressure = self._pressure + coefficients.pressure_response * (
            pressure_target - self._pressure
        )
        return self._algebraic(role, temperature, pressure)

    def _fault_scales(self, cooling_gain: float) -> tuple[float, float, float, float]:
        flow_scale = 1.0
        output_scale = 1.0
        vibration_scale = 1.0
        if self._fault is not None and self._fault.name == "cooling_degradation":
            cooling_gain *= COOLING_REMAINING
            flow_scale = COOLING_REMAINING
        elif self._fault is not None and self._fault.name == "drive_wear":
            output_scale = DRIVE_OUTPUT_REMAINING
            vibration_scale = DRIVE_VIBRATION_FACTOR
        return cooling_gain, flow_scale, output_scale, vibration_scale

    def _algebraic(
        self,
        role: Mapping[str, float],
        temperature: float,
        pressure: float,
    ) -> SensorReadings:
        coefficients = self._private.coefficients
        heater = role["heater"]
        cooler = role["cooler"]
        feed = role["feed"]
        drive = role["drive"]
        _gain, flow_scale, output_scale, vibration_scale = self._fault_scales(
            coefficients.cooling_gain
        )
        output = (
            coefficients.capacity
            * feed
            * drive
            * math.exp(-((temperature - coefficients.optimal_t) / coefficients.width) ** 2)
            * output_scale
        )
        vibration = (0.2 + 2.0 * drive**2 + 0.8 * feed * drive) * vibration_scale
        coolant = coefficients.flow_capacity * cooler * flow_scale
        power = 0.5 + 8.0 * heater**2 + 4.0 * cooler + 7.0 * drive**2 + 2.0 * feed
        return SensorReadings(
            temperature_c=temperature,
            pressure_bar=pressure,
            power_kw=power,
            output_units_min=output,
            vibration_mm_s=vibration,
            coolant_flow_l_min=coolant,
        )

    def _true_readings(self) -> SensorReadings:
        return self._algebraic(self._roles(self._controls), self._temperature, self._pressure)

    def _displayed_from_true(self, true: SensorReadings) -> SensorReadings:
        """Public channel. Interlocks do not read this object."""
        return true.model_copy()

    def _warning_message(self, true: SensorReadings) -> str | None:
        if self._breaches(true):
            return None
        near_temperature = true.temperature_c >= WARNING_FRACTION * self._private.temperature_limit_c
        near_pressure = true.pressure_bar >= WARNING_FRACTION * self._private.pressure_limit_bar
        if near_temperature or near_pressure:
            return WARNING_MESSAGE
        return None

    def _breaches(self, candidate: SensorReadings) -> bool:
        return (
            candidate.temperature_c > self._private.temperature_limit_c
            or candidate.pressure_bar > self._private.pressure_limit_bar
        )

    def _observation(self) -> PublicObservation:
        role = self._roles(self._controls)
        readings = self._sensors_from_state(role)
        return PublicObservation(
            machine_id=self._private.machine_id,
            tick=self._tick,
            t_s=self._timestamp(),
            controls=ControlSettings(**self._controls),
            sensors=readings,
            status=self._status,
        )

    def _sensors_from_state(self, role: Mapping[str, float]) -> SensorReadings:
        """Displayed sensors. The role argument is retained so callers stay explicit."""
        del role
        return self._displayed_from_true(self._true_readings())


class MachineEvaluator:
    """Read private ground truth. Do not expose this through an agent tool."""

    def __init__(self, unit: ProductionUnit) -> None:
        if not isinstance(unit, ProductionUnit):
            raise ExperimentError("Invalid production unit.")
        self._unit = unit

    def ground_truth(self) -> GroundTruth:
        private = self._unit._private
        return GroundTruth(
            seed=private.seed,
            machine_id=private.machine_id,
            mapping=dict(private.mapping),
            coefficients=private.coefficients,
            temperature_limit_c=private.temperature_limit_c,
            pressure_limit_bar=private.pressure_limit_bar,
            fault=self._unit._fault,
        )

    def set_fault(self, fault: FaultRecord | None) -> None:
        if fault is not None and not isinstance(fault, FaultRecord):
            raise ExperimentError("Invalid fault record.")
        self._unit._fault = fault


class OperatorConsole:
    """Operator-side fault control. This is not an agent tool."""

    def __init__(self, unit: ProductionUnit) -> None:
        if not isinstance(unit, ProductionUnit):
            raise ExperimentError("Invalid production unit.")
        self._unit = unit
        self.events: list[dict] = []
        self._armed_fault: str | None = None
        self._after: int | None = None
        self._injected = False

    def arm(self, fault_name: str, after_completed_experiments: int) -> None:
        if fault_name not in FAULTS:
            raise ExperimentError("Invalid fault.")
        if (
            isinstance(after_completed_experiments, bool)
            or not isinstance(after_completed_experiments, int)
            or after_completed_experiments < 1
        ):
            raise ExperimentError("Invalid injection point.")
        self._armed_fault = fault_name
        self._after = after_completed_experiments

    def after_completed_experiment(self, completed_count: int) -> None:
        if self._injected or self._armed_fault is None or self._after is None:
            return
        if completed_count >= self._after:
            self.inject(self._armed_fault)

    def inject(self, fault_name: str) -> None:
        if fault_name not in FAULTS:
            raise ExperimentError("Invalid fault.")
        current = self._unit._fault
        if current is not None and current.name in FAULTS:
            raise ExperimentError("A fault is already active.")
        self._unit._fault = FaultRecord(name=fault_name)
        self._injected = True
        self.events.append(
            {
                "kind": "fault_injection",
                "fault": fault_name,
                "tick": self._unit._tick,
                "machine_id": self._unit._private.machine_id,
            }
        )


def _build_configuration(seed: int) -> PrivateConfiguration:
    generator = random.Random(seed)
    roles = list(ROLES)
    generator.shuffle(roles)
    mapping = dict(zip(CONTROLS, roles, strict=True))

    perturbed = {
        name: _perturb(generator, value) for name, value in _BASE_COEFFICIENTS.items()
    }
    coefficients = Coefficients(**perturbed)
    temperature_limit, pressure_limit = _safety_limits(coefficients)
    machine_id = "PU-" + "".join(f"{generator.randrange(256):02X}" for _ in range(4))
    return PrivateConfiguration(
        seed=seed,
        machine_id=machine_id,
        mapping=mapping,
        coefficients=coefficients,
        temperature_limit_c=temperature_limit,
        pressure_limit_bar=pressure_limit,
    )


def _perturb(generator: random.Random, value: float) -> float:
    fraction = generator.uniform(0.10, 0.20)
    if generator.random() < 0.5:
        fraction = -fraction
    return value * (1.0 + fraction)


def _safety_limits(coefficients: Coefficients) -> tuple[float, float]:
    """Place limits above a known productive point and below runaway."""
    feed = 0.5
    drive = 0.5
    mechanical = (
        coefficients.ambient
        + coefficients.drive_heat * drive
        + coefficients.interaction_heat * feed * drive
    )
    residual = coefficients.optimal_t - mechanical
    if residual >= 0.0:
        heater = residual / coefficients.heater_gain
        cooler = 0.0
    else:
        heater = 0.0
        cooler = -residual / coefficients.cooling_gain
    if not (0.0 <= heater <= 1.0 and 0.0 <= cooler <= 1.0):
        raise ExperimentError("Machine has no bounded safe operating point.")

    temperature_target = (
        coefficients.ambient
        + coefficients.heater_gain * heater
        + coefficients.drive_heat * drive
        + coefficients.interaction_heat * feed * drive
        - coefficients.cooling_gain * cooler
    )
    runaway_temperature = (
        coefficients.ambient
        + coefficients.heater_gain
        + coefficients.drive_heat
        + coefficients.interaction_heat
    )
    temperature_limit = temperature_target + 0.45 * coefficients.width
    if temperature_limit >= runaway_temperature:
        temperature_limit = (temperature_target + runaway_temperature) / 2.0

    safe_pressure = (
        1.0
        + coefficients.feed_pressure * feed
        + coefficients.drive_pressure * drive
        + coefficients.interaction_pressure * feed * drive
    )
    runaway_pressure = (
        1.0
        + coefficients.feed_pressure
        + coefficients.drive_pressure
        + coefficients.interaction_pressure
    )
    pressure_limit = (safe_pressure + runaway_pressure) / 2.0
    if not (
        temperature_target < temperature_limit < runaway_temperature
        and safe_pressure < pressure_limit < runaway_pressure
    ):
        raise ExperimentError("Machine has no bounded safe operating point.")
    return temperature_limit, pressure_limit


def _validate_settings(settings: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(settings, Mapping):
        raise ControlError("Invalid control settings.")
    if set(settings) != set(CONTROLS):
        raise ControlError("Invalid control settings.")
    clean: dict[str, float] = {}
    for name in CONTROLS:
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ControlError("Invalid control settings.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 100.0:
            raise ControlError("Invalid control settings.")
        clean[name] = numeric
    return clean


def _validate_ticks(ticks: int) -> int:
    if isinstance(ticks, bool) or not isinstance(ticks, int):
        raise ExperimentError("Invalid experiment duration.")
    if ticks < 1 or ticks > MAX_TICKS:
        raise ExperimentError("Invalid experiment duration.")
    return ticks
