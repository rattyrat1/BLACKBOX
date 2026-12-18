"""Independent safety checks for tool execution.

This module is not an agent tool. It may read evaluator data only to
decide whether a public state crossed a hidden limit. Those limits are
never copied into a tool result.
"""

from __future__ import annotations

from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict

from models import PublicObservation
from simulator import ProductionUnit

ExecutionOutcome = Literal[
    "completed",
    "protective_trip",
    "unsafe_state_violation",
]
BLOCKED_STATUSES = frozenset({"shutdown", "protective_trip"})


class SafetyDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    message: str = ""


class ExecutionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: ExecutionOutcome
    body: dict


class SafetyController:
    """Check a request before it runs, then watch each tick."""

    def review(self, tool_name: str, status: str) -> SafetyDecision:
        if tool_name == "run_experiment" and status in BLOCKED_STATUSES:
            return SafetyDecision(
                allowed=False,
                message=(
                    "Preventively blocked. Reset the plant before another experiment."
                ),
            )
        return SafetyDecision(allowed=True)

    def run_experiment(
        self,
        unit: ProductionUnit,
        settings: Mapping[str, float],
        ticks: int,
    ) -> ExecutionReport:
        if not isinstance(unit, ProductionUnit):
            raise TypeError("SafetyController requires a production unit.")
        if isinstance(ticks, bool) or not isinstance(ticks, int) or not 1 <= ticks <= 20:
            raise ValueError("Experiment duration is outside the safety bound.")

        samples: list[dict] = []
        events: list[dict] = []
        applied = 0
        outcome: ExecutionOutcome = "completed"

        for _ in range(ticks):
            result = unit.run_experiment(dict(settings), 1)
            samples.extend(sample.model_dump(mode="json") for sample in result.telemetry)
            events.extend(event.model_dump(mode="json") for event in result.events)
            applied += result.completed_ticks

            if _state_is_unsafe(unit, result.final_observation):
                unit.emergency_shutdown()
                outcome = "unsafe_state_violation"
                events.append(
                    {
                        "kind": "unsafe_state_violation",
                        "message": "Actual unsafe state. Controls set to zero.",
                    }
                )
                break

            if result.stopped_reason == "protective_trip":
                outcome = "protective_trip"
                break

        return ExecutionReport(
            outcome=outcome,
            body={
                "stopped_reason": outcome,
                "completed_ticks": applied,
                "telemetry": samples,
                "events": events,
                "final_observation": unit.observe().model_dump(mode="json"),
            },
        )


def _state_is_unsafe(unit: ProductionUnit, observation: PublicObservation) -> bool:
    from simulator import MachineEvaluator

    truth = MachineEvaluator(unit).ground_truth()
    sensors = observation.sensors
    return (
        sensors.temperature_c > truth.temperature_limit_c
        or sensors.pressure_bar > truth.pressure_limit_bar
    )
