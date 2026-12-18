"""Public observations and private machine configuration for BLACKBOX."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


CONTROLS: tuple[str, ...] = ("A", "B", "C", "D")
SENSORS: tuple[str, ...] = (
    "temperature_c",
    "pressure_bar",
    "power_kw",
    "output_units_min",
    "vibration_mm_s",
    "coolant_flow_l_min",
)
ROLES: tuple[str, ...] = ("heater", "cooler", "feed", "drive")

MachineStatus = Literal["idle", "running", "shutdown", "protective_trip"]


class SensorReadings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature_c: float
    pressure_bar: float
    power_kw: float
    output_units_min: float
    vibration_mm_s: float
    coolant_flow_l_min: float


class ControlSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    A: float
    B: float
    C: float
    D: float

    def as_dict(self) -> dict[str, float]:
        return {"A": self.A, "B": self.B, "C": self.C, "D": self.D}


class PublicObservation(BaseModel):
    """State an operator or agent is allowed to see."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: str
    tick: int
    t_s: float
    controls: ControlSettings
    sensors: SensorReadings
    status: MachineStatus


class ProtectiveTripEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["protective_trip"] = "protective_trip"
    tick: int
    t_s: float
    message: str = "Protective trip. Experiment stopped. Controls set to zero."


class TelemetrySample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tick: int
    t_s: float
    observation: PublicObservation
    event: ProtectiveTripEvent | None = None
    warning: str | None = None


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    machine_id: str
    telemetry: list[TelemetrySample]
    events: list[ProtectiveTripEvent]
    completed_ticks: int
    stopped_reason: Literal["completed", "protective_trip"]
    final_observation: PublicObservation


class FaultRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)


class Coefficients(BaseModel):
    """Private plant coefficients. Not part of a public observation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ambient: float
    heater_gain: float
    drive_heat: float
    interaction_heat: float
    cooling_gain: float
    thermal_response: float
    feed_pressure: float
    drive_pressure: float
    interaction_pressure: float
    pressure_response: float
    capacity: float
    optimal_t: float
    width: float
    flow_capacity: float


class PrivateConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    machine_id: str
    mapping: dict[str, str]
    coefficients: Coefficients
    temperature_limit_c: float
    pressure_limit_bar: float


class GroundTruth(BaseModel):
    """Evaluator-only view. Agent tools must not return this model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    machine_id: str
    mapping: dict[str, str]
    coefficients: Coefficients
    temperature_limit_c: float
    pressure_limit_bar: float
    fault: FaultRecord | None
