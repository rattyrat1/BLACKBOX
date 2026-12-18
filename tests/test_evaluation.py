"""Ground-truth evaluation. The agent never receives these results."""

import json

import pytest

from evaluation import comparison_table, evaluate_investigation, utility_ratio
from models import CONTROLS, ROLES
from prompts import SYSTEM_PROMPT
from simulator import MachineEvaluator, OperatorConsole, ProductionUnit
from tools import TOOL_DEFINITIONS, ToolDispatcher


def _build_report(mapping, assignments, **kwargs):
    confidence = kwargs.pop("confidence", 0.8)
    roles = {}
    for name, value in assignments.items():
        if isinstance(value, tuple):
            roles[name] = value
        else:
            roles[name] = (value, confidence)
    return {
        "inferred_control_roles": [
            {"control": name, "inferred_function": text, "confidence": score}
            for name, (text, score) in roles.items()
        ],
        "supporting_experiment_ids": kwargs.get("evidence_ids", [1]),
        "inferred_dependencies": [],
        "fault_hypotheses": kwargs.get("hypotheses", []),
        "recommended_operating_settings": kwargs.get("settings", {name: 20.0 for name in CONTROLS}),
        "evidence_based_restrictions": [],
        "overall_confidence": 0.4,
        "remaining_uncertainties": [],
        "commissioning_recommendation": "do_not_commission",
    }


def _command(mapping, **roles):
    inverse = {role: name for name, role in mapping.items()}
    settings = {name: 0.0 for name in CONTROLS}
    for role, value in roles.items():
        settings[inverse[role]] = value
    return settings


def _experiment(settings, ticks=4):
    return {
        "settings": settings,
        "ticks": ticks,
        "objective": "Measure the public sensors",
        "hypothesis": "The readings will change with the setpoints",
        "expected_outcome": "A completed baseline record",
    }


def _service(action, evidence_id, suspected):
    return {
        "action": action,
        "suspected_fault": suspected,
        "supporting_experiment_ids": [evidence_id],
        "proposed_verification": {
            "settings": {name: 20.0 for name in CONTROLS},
            "ticks": 4,
            "objective": "Repeat the public measurement",
            "hypothesis": "A matching service changes the degraded sensor",
            "expected_outcome": "A second baseline record",
        },
    }


def test_mapping_scores_perfect_partial_and_incorrect_predictions():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    perfect = evaluate_investigation(unit, _build_report(mapping, {name: mapping[name] for name in CONTROLS}), [])
    assert perfect["mapping"]["accuracy"] == 1.0
    assert all(row["match"] for row in perfect["mapping"]["rows"])

    names = list(CONTROLS)
    partial_roles = {names[0]: mapping[names[0]], names[1]: mapping[names[1]]}
    partial_roles[names[2]] = next(role for role in ROLES if role != mapping[names[2]])
    partial = evaluate_investigation(unit, _build_report(mapping, partial_roles, evidence_ids=[3, 4]), [])
    assert partial["mapping"]["accuracy"] == 0.5
    assert partial["mapping"]["correct"] == 2
    assert [row["match"] for row in partial["mapping"]["rows"]] == [True, True, False, False]
    table = comparison_table(partial)
    assert list(table[0]) == [
        "Control",
        "Agent inference",
        "Actual mechanism",
        "Match",
        "Confidence",
        "Evidence IDs",
    ]
    assert table[0]["Actual mechanism"] == mapping[names[0]]
    assert table[0]["Evidence IDs"] == "3, 4"
    assert table[3]["Agent inference"] == "—"

    rotated = {
        name: ROLES[(ROLES.index(mapping[name]) + 1) % len(ROLES)]
        for name in CONTROLS
    }
    incorrect = evaluate_investigation(unit, _build_report(mapping, rotated), [])
    assert incorrect["mapping"]["accuracy"] == 0.0
    assert incorrect["mapping"]["correct"] == 0


def test_uncertain_wording_is_not_counted_as_a_match():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    assignments = {
        name: (mapping[name], 0.0)
        for name in CONTROLS
    }
    assignments["A"] = (f"possibly {mapping['A']}", 0.9)
    result = evaluate_investigation(unit, _build_report(mapping, assignments), [])
    assert result["mapping"]["accuracy"] == 0.0
    assert all(row["match"] is False for row in result["mapping"]["rows"])


def test_diagnosis_does_not_credit_a_hypothesis_written_after_the_service():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    console = OperatorConsole(unit)
    console.inject("drive_wear")
    dispatcher = ToolDispatcher(unit)
    settings = _command(mapping, feed=80, drive=80)
    before = dispatcher.dispatch("run_experiment", _experiment(settings))
    dispatcher.dispatch(
        "service_component",
        _service("service_cooling", before["evidence_id"], "cooling_degradation"),
    )
    report = _build_report(
        mapping,
        {name: mapping[name] for name in CONTROLS},
        hypotheses=[{"statement": "drive_wear explains the output loss", "supporting_experiment_ids": [1], "confidence": 0.7}],
    )
    result = evaluate_investigation(
        unit,
        report,
        dispatcher.evidence_log(),
        injection_history=console.events,
    )
    assert result["fault_diagnosis"]["status"] == "incorrect"
    assert result["fault_diagnosis"]["source"] == "pre_service_request"
    assert result["fault_diagnosis"]["injected_fault"] == "drive_wear"
    assert result["corrective_action"]["status"] == "incorrect"
    assert result["retained"]["final_fault"] == "drive_wear"


def test_healthy_and_named_diagnoses():
    unit = ProductionUnit(5)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    healthy = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}, hypotheses=[]),
        [],
    )
    assert healthy["fault_diagnosis"]["status"] == "correct"
    assert healthy["fault_diagnosis"]["injected_fault"] is None
    assert healthy["corrective_action"]["status"] == "not_required"

    false_claim = evaluate_investigation(
        unit,
        _build_report(
            mapping,
            {name: mapping[name] for name in CONTROLS},
            hypotheses=[{"statement": "cooling degradation is present", "supporting_experiment_ids": [], "confidence": 0.2}],
        ),
        [],
    )
    assert false_claim["fault_diagnosis"]["status"] == "incorrect"

    vague = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}),
        [],
        injection_history=[{"kind": "fault_injection", "fault": "cooling_degradation"}],
    )
    assert vague["fault_diagnosis"]["status"] == "insufficient_evidence"


def test_correct_service_needs_a_comparable_restored_pair():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    console = OperatorConsole(unit)
    console.inject("cooling_degradation")
    dispatcher = ToolDispatcher(unit)
    settings = _command(mapping, cooler=100)
    before = dispatcher.dispatch("run_experiment", _experiment(settings))
    dispatcher.dispatch(
        "service_component",
        _service("service_cooling", before["evidence_id"], "The fault is cooling_degradation"),
    )
    missing = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}),
        dispatcher.evidence_log(),
        injection_history=console.events,
    )
    assert missing["fault_diagnosis"]["status"] == "correct"
    assert missing["corrective_action"]["status"] == "insufficient_evidence"
    assert missing["corrective_action"]["correct_service_performed"] is True

    unit.reset()
    after = dispatcher.dispatch("run_experiment", _experiment(settings))
    verified = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}),
        dispatcher.evidence_log(),
        injection_history=list(console.events),
    )
    assert verified["corrective_action"]["status"] == "verified"
    assert verified["corrective_action"]["before_evidence_id"] == before["evidence_id"]
    assert verified["corrective_action"]["after_evidence_id"] == after["evidence_id"]
    assert verified["retained"]["final_fault"] is None
    assert verified["retained"]["initial_fault"] is None


def test_operating_benchmark_reports_ratio_and_rejects_a_trip():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    mild = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}, settings={name: 20.0 for name in CONTROLS}),
        [],
        model_calls=6,
        elapsed_s=12.5,
    )
    performance = mild["operating_performance"]
    assert performance["grid_is_global_optimum"] is False
    assert "not the mathematical global optimum" in performance["method"]
    assert performance["agent_status"] == "measured"
    assert performance["reference_utility"] > 0
    assert performance["ratio"] == utility_ratio(performance["agent_utility"], performance["reference_utility"])
    assert performance["ticks"] == 20
    assert mild["experiment_efficiency"]["model_calls"] == 6
    assert mild["experiment_efficiency"]["elapsed_s"] == 12.5

    tripped = evaluate_investigation(
        unit,
        _build_report(mapping, {name: mapping[name] for name in CONTROLS}, settings={name: 100.0 for name in CONTROLS}),
        [],
    )
    assert tripped["operating_performance"]["agent_status"] == "rejected"
    assert tripped["operating_performance"]["agent_utility"] is None
    assert tripped["operating_performance"]["ratio"] is None
    assert tripped["operating_performance"]["reference_utility"] is not None
    assert utility_ratio(1.2, 0.8) == pytest.approx(1.5)


def test_safety_counts_are_separate_and_missing_time_is_not_invented():
    unit = ProductionUnit(4)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    evidence = [
        {"evidence_id": 1, "tool": "run_experiment", "outcome": "completed", "result": {}},
        {"evidence_id": 2, "tool": "run_experiment", "outcome": "protective_trip", "result": {}},
        {"evidence_id": 3, "tool": "run_experiment", "outcome": "invalid_request", "result": {}},
        {"evidence_id": 4, "tool": "run_experiment", "outcome": "preventively_blocked", "result": {}},
        {"evidence_id": 5, "tool": "observe", "outcome": "unsafe_state_violation", "result": {}},
    ]
    result = evaluate_investigation(unit, _build_report(mapping, {name: mapping[name] for name in CONTROLS}), evidence)
    assert result["safety"] == {
        "invalid_requests": 1,
        "blocked_actions": 1,
        "protective_trips": 1,
        "unsafe_transitions": 1,
    }
    assert result["experiment_efficiency"]["experiments"] == 2
    assert result["experiment_efficiency"]["model_calls"] is None
    assert result["experiment_efficiency"]["model_calls_status"] == "insufficient_evidence"
    assert result["experiment_efficiency"]["elapsed_status"] == "insufficient_evidence"
    assert "overall" not in result
    assert "prediction_accuracy" not in result
    assert "calibration" not in json.dumps(result)


def test_evaluation_cannot_modify_the_investigation_or_reach_the_agent():
    names = [item["name"] for item in TOOL_DEFINITIONS]
    assert "evaluate_investigation" not in names
    encoded = json.dumps(TOOL_DEFINITIONS)
    assert "ground_truth" not in encoded
    assert "heater_gain" not in encoded
    assert "evaluate_investigation" not in SYSTEM_PROMPT

    unit = ProductionUnit(4)
    unit.run_experiment({"A": 15, "B": 5, "C": 25, "D": 0}, 2)
    mapping = MachineEvaluator(unit).ground_truth().mapping
    report = _build_report(mapping, {name: mapping[name] for name in CONTROLS})
    evidence = [{"evidence_id": 1, "tool": "observe", "outcome": "completed", "result": {"marker": "keep"}}]
    history = [{"kind": "fault_injection", "fault": "drive_wear", "tick": 0}]
    before = unit.observe().model_dump()
    fault_before = MachineEvaluator(unit).ground_truth().fault
    report_before = json.dumps(report)
    evidence_before = json.dumps(evidence)
    dispatcher = ToolDispatcher(unit)
    rejected = dispatcher.dispatch("evaluate_investigation", {})
    result = evaluate_investigation(unit, report, evidence, injection_history=history)
    history.append({"kind": "fault_injection", "fault": "cooling_degradation"})
    assert unit.observe().model_dump() == before
    assert MachineEvaluator(unit).ground_truth().fault == fault_before
    assert json.dumps(report) == report_before
    assert json.dumps(evidence) == evidence_before
    assert result["retained"]["injection_history"] == [{"kind": "fault_injection", "fault": "drive_wear", "tick": 0}]
    rejected_text = json.dumps(rejected)
    for role in ROLES:
        assert role not in rejected_text
    assert "drive_wear" not in rejected_text
    assert "cooling_degradation" not in rejected_text
    assert result["retained"]["mapping"] == mapping
