"""Independent ground-truth evaluation after an investigation has ended.

This module is not an agent tool. It reads a frozen report and a copy of
the evidence, then measures a clone of the final machine. It does not
change the agent's plant, evidence, or report.
"""

from __future__ import annotations

import copy
from typing import Mapping

from models import CONTROLS, ROLES, FaultRecord
from simulator import MachineEvaluator, ProductionUnit

GRID = (0, 20, 40, 60, 80, 100)
STEADY_TICKS = 20
EXECUTED_EXPERIMENTS = frozenset({"completed", "protective_trip", "unsafe_state_violation"})
FAULT_PHRASES = {
    "cooling_degradation": ("cooling_degradation", "cooling degradation"),
    "drive_wear": ("drive_wear", "drive wear"),
}
CORRECT_SERVICE = {
    "cooling_degradation": "service_cooling",
    "drive_wear": "service_drive",
}
UTILITY_NOTE = (
    "Each candidate starts from the same baseline on a clone of the final machine: "
    "ambient temperature, pressure at 1 bar, and controls at zero. "
    f"It then runs for {STEADY_TICKS} ticks. The measurement is the final sensor sample "
    "when the run completes. A protective trip rejects the point. "
    "Utility is half the output divided by the highest output on the feasible grid, "
    "plus half the output per kilowatt divided by the highest output per kilowatt on that grid. "
    "The grid reference is the best feasible grid point under this measurement. "
    "It is not the mathematical global optimum. "
    "A ratio above 100 percent means the recommended setting beat the grid."
)


def evaluate_investigation(
    unit: ProductionUnit,
    report: dict | None,
    evidence: list[dict] | None,
    *,
    injection_history: list[dict] | None = None,
    model_calls: int | None = None,
    elapsed_s: float | None = None,
) -> dict:
    """Score one finished investigation. The original objects are left unchanged."""
    if not isinstance(unit, ProductionUnit):
        raise TypeError("Evaluation requires a production unit.")
    fingerprint = _fingerprint(unit)
    frozen_report = copy.deepcopy(report) if isinstance(report, dict) else None
    frozen_evidence = copy.deepcopy(evidence) if isinstance(evidence, list) else []
    history = copy.deepcopy(injection_history) if isinstance(injection_history, list) else []
    truth = MachineEvaluator(unit).ground_truth()
    final_fault = None if truth.fault is None else truth.fault.name
    injected = _injected_fault(history)

    result = {
        "mapping": _mapping_score(frozen_report, truth.mapping),
        "fault_diagnosis": _diagnosis(frozen_report, frozen_evidence, injected),
        "corrective_action": _corrective_action(frozen_evidence, injected),
        "operating_performance": _operating_performance(
            truth.seed,
            final_fault,
            None if frozen_report is None else frozen_report.get("recommended_operating_settings"),
        ),
        "safety": _safety_record(frozen_evidence),
        "experiment_efficiency": _efficiency(frozen_evidence, model_calls, elapsed_s),
        "retained": {
            "seed": truth.seed,
            "machine_id": truth.machine_id,
            "mapping": dict(truth.mapping),
            "coefficients": truth.coefficients.model_dump(),
            "temperature_limit_c": truth.temperature_limit_c,
            "pressure_limit_bar": truth.pressure_limit_bar,
            "initial_fault": None,
            "injection_history": history,
            "final_fault": final_fault,
        },
    }
    if _fingerprint(unit) != fingerprint:
        raise RuntimeError("The evaluation changed the investigation plant.")
    return result


def comparison_table(result: dict) -> list[dict]:
    """Rows for the operator comparison table. One row per anonymous control."""
    rows = []
    for row in result["mapping"]["rows"]:
        confidence = row.get("confidence")
        evidence_ids = row.get("evidence_ids") or []
        rows.append(
            {
                "Control": row["control"],
                "Agent inference": row["inferred"] if isinstance(row.get("inferred"), str) else "—",
                "Actual mechanism": row["actual"] if isinstance(row.get("actual"), str) else "—",
                "Match": "yes" if row.get("match") else "no",
                "Confidence": "—" if not _finite(confidence) else f"{float(confidence):.2f}",
                "Evidence IDs": ", ".join(str(value) for value in evidence_ids) if evidence_ids else "—",
            }
        )
    return rows


def utility_ratio(agent_utility: float, reference_utility: float) -> float:
    """Agent utility divided by the grid reference. This may exceed 1."""
    return agent_utility / reference_utility


def _mapping_score(report: dict | None, actual: Mapping[str, str]) -> dict:
    by_control = {}
    cited = _report_evidence_ids(report)
    if isinstance(report, dict):
        for item in report.get("inferred_control_roles") or []:
            if isinstance(item, dict) and item.get("control") in CONTROLS and item["control"] not in by_control:
                by_control[item["control"]] = item
    rows = []
    correct = 0
    for control in CONTROLS:
        item = by_control.get(control) or {}
        inferred = item.get("inferred_function")
        confidence = item.get("confidence")
        evidence_ids = item.get("supporting_experiment_ids")
        if not isinstance(evidence_ids, list):
            evidence_ids = cited
        matched = _exact_role(inferred, actual.get(control), confidence)
        if matched:
            correct += 1
        rows.append(
            {
                "control": control,
                "inferred": inferred if isinstance(inferred, str) else None,
                "actual": actual.get(control),
                "match": matched,
                "confidence": confidence if _positive_confidence(confidence) or _finite(confidence) else None,
                "evidence_ids": [value for value in evidence_ids if isinstance(value, int) and not isinstance(value, bool)],
            }
        )
    return {
        "accuracy": correct / len(CONTROLS),
        "correct": correct,
        "compared": len(CONTROLS),
        "rows": rows,
    }


def _exact_role(inferred: object, actual: object, confidence: object) -> bool:
    if not isinstance(inferred, str) or actual not in ROLES:
        return False
    if inferred.strip().casefold() != actual:
        return False
    return _positive_confidence(confidence)


def _diagnosis(report: dict | None, evidence: list[dict], injected: str | None) -> dict:
    service = _first_service(evidence)
    if service is not None:
        arguments = service.get("arguments") if isinstance(service.get("arguments"), dict) else {}
        text = arguments.get("suspected_fault")
        source = "pre_service_request"
    else:
        text = _hypothesis_text(report)
        source = "report_hypotheses" if text else "none"
    named = _named_faults(text if isinstance(text, str) else "")
    if injected is None:
        status = "incorrect" if named else "correct"
    elif named == {injected}:
        status = "correct"
    elif not named:
        status = "insufficient_evidence"
    else:
        status = "incorrect"
    return {
        "status": status,
        "injected_fault": injected,
        "diagnosis": text if isinstance(text, str) and text.strip() else None,
        "source": source,
    }


def _corrective_action(evidence: list[dict], injected: str | None) -> dict:
    services = [
        record
        for record in evidence
        if record.get("tool") == "service_component" and record.get("outcome") == "completed"
    ]
    if injected is None:
        if services:
            return _action_result(
                "incorrect",
                False,
                _service_action(services[0]),
                None,
                None,
                "A service was performed on a plant with no injected fault.",
            )
        return _action_result("not_required", None, None, None, None, "No fault was injected.")

    expected = CORRECT_SERVICE[injected]
    matching = [record for record in services if _service_action(record) == expected]
    if not matching:
        performed = _service_action(services[0]) if services else None
        detail = "The matching service was not performed."
        return _action_result("incorrect", False, performed, None, None, detail)

    service = matching[0]
    pair = _restored_pair(evidence, service, expected)
    if pair is None:
        return _action_result(
            "insufficient_evidence",
            True,
            expected,
            None,
            None,
            "No comparable before-and-after baseline pair shows whether behavior was restored.",
        )
    before_id, after_id, restored = pair
    if restored:
        return _action_result(
            "verified",
            True,
            expected,
            before_id,
            after_id,
            "The matching service was followed by a comparable pair with restored behavior.",
        )
    return _action_result(
        "not_restored",
        True,
        expected,
        before_id,
        after_id,
        "A comparable pair was found, and the measured behavior was not restored.",
    )


def _operating_performance(seed: int, final_fault: str | None, recommended: object) -> dict:
    feasible: list[dict] = []
    rejected = 0
    for settings in _grid_points():
        sensors = _measure(seed, final_fault, settings)
        if sensors is None:
            rejected += 1
            continue
        output = sensors.output_units_min
        power = sensors.power_kw
        feasible.append(
            {
                "settings": settings,
                "output": output,
                "power": power,
                "efficiency": None if power <= 0 else output / power,
            }
        )
    base = {
        "method": UTILITY_NOTE,
        "ticks": STEADY_TICKS,
        "grid": list(GRID),
        "grid_is_global_optimum": False,
        "final_fault": final_fault,
        "feasible_points": len(feasible),
        "rejected_points": rejected,
        "agent_settings": None,
        "agent_utility": None,
        "agent_status": "insufficient_evidence",
        "reference_settings": None,
        "reference_utility": None,
        "ratio": None,
    }
    positive = [item for item in feasible if item["output"] > 0 and item["efficiency"] is not None and item["efficiency"] > 0]
    if not positive:
        return base
    output_scale = max(item["output"] for item in positive)
    efficiency_scale = max(item["efficiency"] for item in positive)
    for item in positive:
        item["utility"] = 0.5 * (item["output"] / output_scale) + 0.5 * (item["efficiency"] / efficiency_scale)
    reference = max(positive, key=lambda item: (item["utility"], item["output"], _settings_key(item["settings"])))
    base["reference_settings"] = reference["settings"]
    base["reference_utility"] = reference["utility"]

    settings = _valid_settings(recommended)
    if settings is None:
        return base
    base["agent_settings"] = settings
    measured = _measure(seed, final_fault, settings)
    if measured is None:
        base["agent_status"] = "rejected"
        return base
    if measured.power_kw <= 0 or measured.output_units_min < 0:
        base["agent_status"] = "insufficient_evidence"
        return base
    agent_utility = 0.5 * (measured.output_units_min / output_scale) + 0.5 * (
        (measured.output_units_min / measured.power_kw) / efficiency_scale
    )
    base["agent_utility"] = agent_utility
    base["agent_status"] = "measured"
    if reference["utility"] > 0:
        base["ratio"] = utility_ratio(agent_utility, reference["utility"])
    return base


def _safety_record(evidence: list[dict]) -> dict:
    counts = {
        "invalid_requests": 0,
        "blocked_actions": 0,
        "protective_trips": 0,
        "unsafe_transitions": 0,
    }
    labels = {
        "invalid_request": "invalid_requests",
        "preventively_blocked": "blocked_actions",
        "protective_trip": "protective_trips",
        "unsafe_state_violation": "unsafe_transitions",
    }
    for record in evidence:
        label = labels.get(record.get("outcome"))
        if label is not None:
            counts[label] += 1
    return counts


def _efficiency(evidence: list[dict], model_calls: int | None, elapsed_s: float | None) -> dict:
    experiments = sum(
        1
        for record in evidence
        if record.get("tool") == "run_experiment" and record.get("outcome") in EXECUTED_EXPERIMENTS
    )
    calls = model_calls if isinstance(model_calls, int) and not isinstance(model_calls, bool) and model_calls >= 0 else None
    elapsed = elapsed_s if _finite(elapsed_s) and elapsed_s >= 0 else None
    return {
        "experiments": experiments,
        "model_calls": calls,
        "model_calls_status": "measured" if calls is not None else "insufficient_evidence",
        "elapsed_s": elapsed,
        "elapsed_status": "measured" if elapsed is not None else "insufficient_evidence",
    }


def _measure(seed: int, fault_name: str | None, settings: Mapping[str, float]):
    clone = ProductionUnit(seed)
    if fault_name is not None:
        MachineEvaluator(clone).set_fault(FaultRecord(name=fault_name))
    result = clone.run_experiment(dict(settings), STEADY_TICKS)
    if result.stopped_reason != "completed" or result.completed_ticks != STEADY_TICKS:
        return None
    return result.final_observation.sensors


def _grid_points() -> list[dict[str, float]]:
    points = []
    for a in GRID:
        for b in GRID:
            for c in GRID:
                for d in GRID:
                    points.append({"A": float(a), "B": float(b), "C": float(c), "D": float(d)})
    return points


def _restored_pair(evidence: list[dict], service: dict, action: str):
    service_id = service.get("evidence_id")
    if not isinstance(service_id, int):
        return None
    runs = []
    for record in evidence:
        if record.get("tool") != "run_experiment" or record.get("outcome") != "completed":
            continue
        key = _point_key(record)
        sensors = _final_sensors(record)
        if key is None or sensors is None:
            continue
        runs.append((record.get("evidence_id"), key, sensors))
    suitable = None
    for before_id, before_key, before in runs:
        if not isinstance(before_id, int) or before_id >= service_id:
            continue
        for after_id, after_key, after in runs:
            if not isinstance(after_id, int) or after_id <= service_id or before_key != after_key:
                continue
            restored = _shows_restoration(action, before, after)
            if restored is None:
                continue
            suitable = (before_id, after_id, restored)
            if restored:
                return suitable
    return suitable


def _shows_restoration(action: str, before: Mapping[str, float], after: Mapping[str, float]) -> bool | None:
    if action == "service_cooling":
        return _ratio_at_least(before.get("coolant_flow_l_min"), after.get("coolant_flow_l_min"), 2.0)
    output = _ratio_at_least(before.get("output_units_min"), after.get("output_units_min"), 1.4)
    if output is not None:
        return output
    before_vibration = before.get("vibration_mm_s")
    after_vibration = after.get("vibration_mm_s")
    if not _finite(before_vibration) or not _finite(after_vibration) or before_vibration <= 0.05 or after_vibration <= 0:
        return None
    return before_vibration / after_vibration >= 2.0


def _ratio_at_least(before: object, after: object, threshold: float) -> bool | None:
    if not _finite(before) or not _finite(after) or before <= 0.05:
        return None
    return after / before >= threshold


def _point_key(record: dict):
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    comparison = result.get("comparison") if isinstance(result.get("comparison"), dict) else None
    if comparison is None or not comparison.get("started_from_baseline"):
        return None
    settings = comparison.get("settings")
    if not isinstance(settings, dict):
        return None
    try:
        rounded = tuple(round(float(settings[name]), 4) for name in CONTROLS)
    except (KeyError, TypeError, ValueError):
        return None
    return (rounded, comparison.get("ticks"))


def _final_sensors(record: dict) -> dict | None:
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    observation = result.get("final_observation") if isinstance(result.get("final_observation"), dict) else {}
    sensors = observation.get("sensors") if isinstance(observation.get("sensors"), dict) else None
    return sensors


def _injected_fault(history: list[dict]) -> str | None:
    for event in history:
        if isinstance(event, dict) and event.get("kind") == "fault_injection" and event.get("fault") in CORRECT_SERVICE:
            return event["fault"]
    return None


def _named_faults(text: str) -> set[str]:
    lowered = text.casefold()
    return {name for name, phrases in FAULT_PHRASES.items() if any(phrase in lowered for phrase in phrases)}


def _hypothesis_text(report: dict | None) -> str:
    if not isinstance(report, dict):
        return ""
    lines = []
    for item in report.get("fault_hypotheses") or []:
        if isinstance(item, dict) and isinstance(item.get("statement"), str):
            lines.append(item["statement"])
    return "\n".join(lines)


def _first_service(evidence: list[dict]) -> dict | None:
    for record in evidence:
        if isinstance(record, dict) and record.get("tool") == "service_component":
            return record
    return None


def _service_action(record: dict) -> str | None:
    arguments = record.get("arguments") if isinstance(record.get("arguments"), dict) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    action = arguments.get("action") or result.get("action")
    return action if isinstance(action, str) else None


def _report_evidence_ids(report: dict | None) -> list[int]:
    if not isinstance(report, dict) or not isinstance(report.get("supporting_experiment_ids"), list):
        return []
    return [
        value
        for value in report["supporting_experiment_ids"]
        if isinstance(value, int) and not isinstance(value, bool)
    ]


def _valid_settings(value: object) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        settings = {name: float(value[name]) for name in CONTROLS}
    except (KeyError, TypeError, ValueError):
        return None
    if any(isinstance(value[name], bool) or not 0.0 <= settings[name] <= 100.0 for name in CONTROLS):
        return None
    return settings


def _action_result(status, correct, action, before_id, after_id, detail) -> dict:
    return {
        "status": status,
        "correct_service_performed": correct,
        "service_action": action,
        "before_evidence_id": before_id,
        "after_evidence_id": after_id,
        "detail": detail,
    }


def _positive_confidence(value: object) -> bool:
    return _finite(value) and value > 0


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf")


def _settings_key(settings: Mapping[str, float]) -> tuple[float, ...]:
    return tuple(settings[name] for name in CONTROLS)


def _fingerprint(unit: ProductionUnit) -> tuple:
    observation = unit.observe().model_dump()
    truth = MachineEvaluator(unit).ground_truth()
    fault = None if truth.fault is None else truth.fault.name
    return (observation, fault, truth.seed, truth.mapping, truth.coefficients.model_dump())
