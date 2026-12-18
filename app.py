"""BLACKBOX operator console.

Launch with `python -m streamlit run app.py`.
The page keeps one production unit and one AgentSession.
A background step runs at most one model request, then the page refreshes.
"""

from __future__ import annotations

import html
import secrets
import threading
import time

import pandas as pd
import streamlit as st

from agent import MAX_API_ATTEMPTS, REQUEST_TIMEOUT_S, TERMINAL_PHASES, AgentSession
from evaluation import comparison_table, evaluate_investigation
from dashboard import (
    css,
    current_warning,
    dependency_lines,
    evidence_detail,
    evidence_rows,
    feed_blocks,
    measured_efficiency,
    relationship_figure,
    safety_label,
    schematic,
    sensor_figure,
    status_strip,
    telemetry_rows,
)
from main import _live_client
from models import SENSORS
from simulator import FAULTS, ExperimentError, OperatorConsole, ProductionUnit

EXPERIMENT_CAP = 14
CALL_CAP = 26


class InvestigationRunner:
    """Runs AgentSession.step off the Streamlit script thread."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.gate = threading.Lock()
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.busy = False
        self.started_at: float | None = None
        self.completed_steps = 0
        self.error_code: str | None = None

    def in_flight(self) -> bool:
        alive = self.thread is not None and self.thread.is_alive()
        return self.busy or alive

    def start(self, session: AgentSession) -> bool:
        with self.gate:
            if self.busy or (self.thread is not None and self.thread.is_alive()):
                return False
            if session.phase in TERMINAL_PHASES:
                return False
            self.busy = True
            self.cancel.clear()
            self.error_code = None
            self.started_at = time.monotonic()

            def work() -> None:
                try:
                    session.step(cancel_check=self.cancel.is_set, plant_lock=self.lock)
                except Exception:
                    self.error_code = "request_error"
                finally:
                    self.busy = False
                    self.started_at = None
                    self.completed_steps += 1

            self.thread = threading.Thread(target=work, name="blackbox-step", daemon=True)
            self.thread.start()
            return True

    def emergency(self, unit: ProductionUnit) -> bool:
        """Zero the plant now. An open request is discarded when it returns."""
        pending = self.in_flight()
        self.cancel.set()
        with self.lock:
            unit.emergency_shutdown()
        return pending


def _ensure_state() -> None:
    if "runner" not in st.session_state:
        st.session_state.runner = InvestigationRunner()
    st.session_state.setdefault("unit", None)
    st.session_state.setdefault("operator", None)
    st.session_state.setdefault("session", None)
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("paused", False)
    st.session_state.setdefault("halted", False)
    st.session_state.setdefault("operator_note", "")
    st.session_state.setdefault("operator_fault", None)
    st.session_state.setdefault("step_seen", 0)
    st.session_state.setdefault("client_checked", False)
    st.session_state.setdefault("client", None)
    st.session_state.setdefault("model", None)
    st.session_state.setdefault("client_message", None)
    st.session_state.setdefault("investigation_started_at", None)
    st.session_state.setdefault("investigation_finished_at", None)
    st.session_state.setdefault("revealed", None)


def _prepare_client() -> None:
    if st.session_state.client_checked:
        return
    st.session_state.client_checked = True
    try:
        client, model = _live_client()
    except RuntimeError as exc:
        st.session_state.client = None
        st.session_state.model = None
        st.session_state.client_message = (
            "Missing XAI_API_KEY." if str(exc) == "Missing XAI_API_KEY." else "The model client could not be created."
        )
        return
    except Exception:
        st.session_state.client = None
        st.session_state.model = None
        st.session_state.client_message = "The model client could not be created."
        return
    st.session_state.client = client
    st.session_state.model = model
    st.session_state.client_message = None


def _budget(name: str, default: int, upper: int) -> int:
    value = st.session_state.get(name, default)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return min(upper, max(1, number))


def _generate() -> None:
    runner: InvestigationRunner = st.session_state.runner
    if runner.in_flight():
        st.session_state.operator_note = (
            "A model request is still open. Wait for it to return, or use Emergency Stop, "
            "before generating a new machine."
        )
        return
    unit = ProductionUnit(secrets.randbelow(2**31))
    st.session_state.unit = unit
    st.session_state.operator = OperatorConsole(unit)
    st.session_state.running = False
    st.session_state.paused = False
    st.session_state.halted = False
    st.session_state.operator_fault = None
    st.session_state.investigation_started_at = None
    st.session_state.investigation_finished_at = None
    st.session_state.revealed = None
    runner.cancel.clear()
    client = st.session_state.client
    if client is None:
        st.session_state.session = None
        st.session_state.operator_note = (
            f"{st.session_state.client_message or 'The model client is unavailable.'} "
            "The machine is live. Autonomous investigation cannot start."
        )
        return
    st.session_state.session = AgentSession(
        unit,
        client,
        model=st.session_state.model or "grok-4.7",
        max_experiments=_budget("experiment_budget", EXPERIMENT_CAP, EXPERIMENT_CAP),
        max_model_calls=_budget("model_call_budget", CALL_CAP, CALL_CAP),
        operator=st.session_state.operator,
    )
    st.session_state.operator_note = "New machine ready. No investigation has started."


def _can_start() -> bool:
    session = st.session_state.session
    runner: InvestigationRunner = st.session_state.runner
    if session is None or st.session_state.halted:
        return False
    if session.phase in TERMINAL_PHASES or runner.in_flight():
        return False
    return True


def _start() -> None:
    if not _can_start():
        return
    st.session_state.running = True
    st.session_state.paused = False
    if st.session_state.investigation_started_at is None:
        st.session_state.investigation_started_at = time.monotonic()
    st.session_state.runner.start(st.session_state.session)


def _pause() -> None:
    if st.session_state.session is None or not st.session_state.running:
        return
    st.session_state.paused = True
    if st.session_state.runner.in_flight():
        st.session_state.operator_note = "Pause applies after the current model request returns."
    else:
        st.session_state.operator_note = "Investigation paused."


def _resume() -> None:
    if st.session_state.session is None or st.session_state.halted:
        return
    if st.session_state.session.phase in TERMINAL_PHASES:
        return
    st.session_state.paused = False
    st.session_state.running = True
    st.session_state.operator_note = ""


def _inject() -> None:
    unit = st.session_state.unit
    operator = st.session_state.operator
    if unit is None or operator is None or st.session_state.halted:
        return
    if st.session_state.session is not None and st.session_state.session.phase in TERMINAL_PHASES:
        return
    choice = st.session_state.get("fault_choice", "random")
    name = secrets.choice(FAULTS) if choice == "random" else choice
    runner: InvestigationRunner = st.session_state.runner
    try:
        with runner.lock:
            operator.inject(name)
    except ExperimentError as exc:
        st.session_state.operator_note = str(exc) if str(exc) in {"Invalid fault.", "A fault is already active."} else "The fault was not injected."
        return
    st.session_state.operator_fault = name
    st.session_state.operator_note = "Hidden fault injected. It is not part of the model context."


def _emergency() -> None:
    unit = st.session_state.unit
    if unit is None:
        return
    pending = st.session_state.runner.emergency(unit)
    st.session_state.running = False
    st.session_state.paused = False
    st.session_state.halted = True
    if pending:
        st.session_state.operator_note = (
            "Controls are at zero. A model request is still open and cannot be interrupted. "
            "Any action it returns will be discarded, and no further control changes will be made."
        )
    else:
        st.session_state.operator_note = (
            "Controls are at zero. Further control changes are halted. "
            "Generate a new machine to investigate again."
        )


def _line(text: object) -> str:
    return html.escape(str(text), quote=True)


def _snapshot(observation):
    """Copy the fields the page renders. The worker may be writing a finished step."""
    runner: InvestigationRunner = st.session_state.runner
    session = st.session_state.session
    with runner.lock:
        if observation is None and st.session_state.unit is not None:
            observation = st.session_state.unit.observe()
        if session is None:
            return observation, {
                "actions": [],
                "report": None,
                "review": None,
                "failure": None,
                "evidence": [],
                "classification": None,
            }
        return observation, {
            "actions": list(session.actions),
            "report": session.report,
            "review": session.review,
            "failure": session.failure,
            "evidence": session.dispatcher.evidence_log(),
            "classification": session.classification,
            "experiments_used": session.experiments_used,
            "max_experiments": session.max_experiments,
            "model_calls": session.model_calls,
            "max_model_calls": session.max_model_calls,
            "phase": session.phase,
        }


def _agent_state() -> str:
    runner: InvestigationRunner = st.session_state.runner
    session = st.session_state.session
    if st.session_state.unit is None:
        return "No machine"
    if runner.cancel.is_set() and runner.in_flight():
        return "Stop requested"
    if runner.in_flight():
        return "Waiting for model"
    if st.session_state.halted:
        return "Stopped"
    if session is None:
        return "No investigation"
    if st.session_state.paused:
        return "Paused"
    return {
        "investigating": "Investigating" if st.session_state.running else "Ready",
        "finalizing": "Finalizing",
        "finished": "Finished",
        "refused": "Refused",
        "api_error": "API failure",
    }.get(session.phase, session.phase)


def _experiments() -> str:
    session = st.session_state.session
    if session is None:
        return "—"
    return f"{session.experiments_used} / {session.max_experiments}"


def _render_header(observation, snapshot: dict) -> None:
    st.markdown("<div class='wordmark'>BLACKBOX</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Autonomous Engineering System</div>", unsafe_allow_html=True)
    sensors = observation.sensors.model_dump() if observation is not None else None
    efficiency = measured_efficiency(sensors)
    warning = None
    if observation is not None:
        warning = current_warning(snapshot["evidence"], observation.tick)
    safety = safety_label(None if observation is None else observation.status, warning)
    machine_id = "—" if observation is None else observation.machine_id
    shown = "—" if efficiency is None else f"{efficiency:.2f}"
    st.markdown(
        status_strip(machine_id, _agent_state(), _experiments(), safety, shown),
        unsafe_allow_html=True,
    )
    if warning and safety == "Warning":
        st.markdown(f"<div class='note'>{_line(warning)}</div>", unsafe_allow_html=True)


def _render_controls() -> None:
    session = st.session_state.session
    runner: InvestigationRunner = st.session_state.runner
    terminal = session is not None and session.phase in TERMINAL_PHASES
    in_flight = runner.in_flight()
    generate = st.container(border=True)
    with generate:
        columns = st.columns([1.3, 1.5, 0.8, 0.8, 1.1])
        columns[0].button("Generate New Machine", on_click=_generate, disabled=in_flight, use_container_width=True)
        columns[1].button(
            "Start Autonomous Investigation",
            on_click=_start,
            disabled=not _can_start() or st.session_state.running,
            use_container_width=True,
        )
        columns[2].button(
            "Pause",
            on_click=_pause,
            disabled=session is None or terminal or st.session_state.halted or not st.session_state.running or st.session_state.paused,
            use_container_width=True,
        )
        columns[3].button(
            "Resume",
            on_click=_resume,
            disabled=session is None or terminal or st.session_state.halted or not st.session_state.paused,
            use_container_width=True,
        )
        columns[4].button("Emergency Stop", key="emergency", on_click=_emergency, disabled=st.session_state.unit is None, use_container_width=True)
        fault_cols = st.columns([1.2, 0.8, 1.4])
        fault_cols[0].selectbox(
            "Fault",
            options=["random", *FAULTS],
            format_func=lambda value: "Random fault" if value == "random" else value,
            key="fault_choice",
            help="Operator selection only. It is not sent to the model.",
        )
        fault_cols[1].button(
            "Inject Hidden Fault",
            on_click=_inject,
            disabled=st.session_state.unit is None or terminal or st.session_state.halted,
            use_container_width=True,
        )
        if session is None:
            fault_cols[2].number_input("Experiment budget", min_value=1, max_value=EXPERIMENT_CAP, value=EXPERIMENT_CAP, key="experiment_budget")
            fault_cols[2].number_input("Model-call budget", min_value=1, max_value=CALL_CAP, value=CALL_CAP, key="model_call_budget")
        else:
            fault_cols[2].markdown(
                f"<div class='note'>Experiment budget {session.experiments_used} / {session.max_experiments}"
                f"<br>Model calls {session.model_calls} / {session.max_model_calls}</div>",
                unsafe_allow_html=True,
            )
        if st.session_state.operator_fault:
            st.markdown(
                f"<div class='note'>Operator record: {_line(st.session_state.operator_fault)}. "
                "This record stays on the operator panel.</div>",
                unsafe_allow_html=True,
            )
        if st.session_state.operator_note:
            st.markdown(f"<div class='note'>{_line(st.session_state.operator_note)}</div>", unsafe_allow_html=True)
        if terminal:
            st.markdown(
                "<div class='note'>This investigation has ended. Generate a new machine before starting another.</div>",
                unsafe_allow_html=True,
            )


def _render_body(observation, snapshot: dict) -> None:
    left, center, right = st.columns([0.27, 0.43, 0.30], gap="small")
    with left:
        panel = st.container(border=True)
        with panel:
            st.markdown("Plant")
            if observation is None:
                st.markdown("<div class='note'>Generate a machine to read live sensors.</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    schematic(observation.controls.as_dict(), observation.sensors.model_dump()),
                    unsafe_allow_html=True,
                )
    with center:
        panel = st.container(border=True)
        with panel:
            st.markdown("Telemetry")
            rows = telemetry_rows(snapshot["evidence"])
            if not rows:
                st.markdown("<div class='note'>No measured telemetry yet.</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div class='note'>Each sensor has its own scale. Vertical lines mark the first sample of an evidence record.</div>",
                    unsafe_allow_html=True,
                )
                for name in SENSORS:
                    st.plotly_chart(sensor_figure(rows, name), use_container_width=True, config={"displayModeBar": False})
    with right:
        panel = st.container(border=True)
        with panel:
            st.markdown("Investigation")
            runner: InvestigationRunner = st.session_state.runner
            blocks = feed_blocks(
                snapshot["actions"],
                snapshot["report"],
                snapshot["review"],
                waiting=runner.in_flight(),
                stop_pending=runner.cancel.is_set() and runner.in_flight(),
                failure=snapshot["failure"],
            )
            for label, value in blocks:
                st.markdown(f"<div class='feed-label'>{_line(label)}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='feed-value'>{_line(value)}</div>", unsafe_allow_html=True)


def _render_tabs(snapshot: dict) -> None:
    log, relationships, commissioning, manual, evaluation = st.tabs(
        ["Investigation Log", "Discovered Relationships", "Commissioning", "Technical Manual", "Evaluation"]
    )
    session = st.session_state.session
    evidence = snapshot["evidence"]
    with log:
        rows = evidence_rows(evidence)
        if not rows:
            st.markdown("<div class='note'>No evidence recorded.</div>", unsafe_allow_html=True)
        else:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            labels = {row["evidence_id"]: f"{row['evidence_id']} · {row['tool']} · {row['outcome']}" for row in rows}
            selected = st.selectbox("Evidence record", options=list(labels), format_func=lambda item: labels[item])
            record = next(item for item in evidence if item.get("evidence_id") == selected)
            _render_detail(evidence_detail(record))
    with relationships:
        figure = relationship_figure(snapshot["report"])
        lines = dependency_lines(snapshot["report"])
        if figure is None and not lines:
            st.markdown("<div class='note'>No agent-reported relationships yet.</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div class='note'>Taken from the agent report. These are not checked against the hidden configuration.</div>",
                unsafe_allow_html=True,
            )
            if figure is not None:
                st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
            for line in lines:
                st.markdown(f"<div class='feed-value'>{_line(line)}</div>", unsafe_allow_html=True)
    with commissioning:
        _render_commissioning(session, snapshot)
    with manual:
        st.markdown(
            "<div class='note'>Technical manual generation is not available in this build.</div>",
            unsafe_allow_html=True,
        )
    with evaluation:
        _render_evaluation(session, snapshot)


def _render_detail(detail: dict) -> None:
    left, right = st.columns(2)
    with left:
        st.markdown("**Settings**")
        settings = detail.get("settings")
        if not isinstance(settings, dict):
            st.markdown("<div class='note'>This record has no control settings.</div>", unsafe_allow_html=True)
        else:
            for name in ("A", "B", "C", "D"):
                if name in settings:
                    st.markdown(f"<div class='note'>{name}: {_line(settings[name])}</div>", unsafe_allow_html=True)
        if detail.get("ticks") is not None:
            st.markdown(f"<div class='note'>Ticks: {_line(detail['ticks'])}</div>", unsafe_allow_html=True)
        for label, key in (("Objective", "objective"), ("Hypothesis", "hypothesis"), ("Expected outcome", "expected_outcome")):
            if detail.get(key):
                st.markdown(
                    f"<div class='feed-label'>{label}</div><div class='feed-value'>{_line(detail[key])}</div>",
                    unsafe_allow_html=True,
                )
    with right:
        st.markdown("**Measured result**")
        sensors = detail.get("sensors") or {}
        if not sensors:
            st.markdown("<div class='note'>This record has no sensor result.</div>", unsafe_allow_html=True)
        else:
            for name, value in sensors.items():
                st.markdown(f"<div class='note'>{_line(name)}: {_line(value)}</div>", unsafe_allow_html=True)
        comparison = detail.get("comparison")
        if isinstance(comparison, dict):
            st.markdown(
                f"<div class='note'>Started from baseline: {_line(comparison.get('started_from_baseline'))}</div>",
                unsafe_allow_html=True,
            )
        if detail.get("message"):
            st.markdown(f"<div class='note'>{_line(detail['message'])}</div>", unsafe_allow_html=True)
        for event in detail.get("events") or []:
            if isinstance(event, dict) and event.get("message"):
                st.markdown(f"<div class='note'>{_line(event['message'])}</div>", unsafe_allow_html=True)


def _render_commissioning(session, snapshot: dict) -> None:
    if session is None or snapshot["review"] is None and snapshot["report"] is None:
        st.markdown("<div class='note'>No commissioning review has been recorded.</div>", unsafe_allow_html=True)
        return
    if snapshot["classification"]:
        st.markdown(
            f"<div class='feed-label'>Classification</div><div class='feed-value'>{_line(snapshot['classification'])}</div>",
            unsafe_allow_html=True,
        )
    review = snapshot["review"] or {}
    if review:
        st.markdown(
            f"<div class='feed-label'>Independent review</div><div class='feed-value'>{_line(review.get('classification', '—'))}</div>",
            unsafe_allow_html=True,
        )
        if review.get("agent_classification"):
            st.markdown(
                f"<div class='feed-label'>Agent classification</div><div class='feed-value'>{_line(review['agent_classification'])}</div>",
                unsafe_allow_html=True,
            )
        if "downgraded" in review:
            st.markdown(
                f"<div class='feed-label'>Downgraded</div><div class='feed-value'>{_line(review['downgraded'])}</div>",
                unsafe_allow_html=True,
            )
        for reason in review.get("reasons") or []:
            st.markdown(f"<div class='feed-value'>{_line(reason)}</div>", unsafe_allow_html=True)
    report = snapshot["report"] or {}
    settings = report.get("recommended_operating_settings")
    if isinstance(settings, dict):
        rendered = ", ".join(f"{name} {settings[name]}" for name in ("A", "B", "C", "D") if name in settings)
        st.markdown(
            f"<div class='feed-label'>Recommended settings</div><div class='feed-value'>{_line(rendered)}</div>",
            unsafe_allow_html=True,
        )


def _stamp_finish() -> None:
    session = st.session_state.session
    if session is None or session.phase not in TERMINAL_PHASES:
        return
    if st.session_state.investigation_started_at is None or st.session_state.investigation_finished_at is not None:
        return
    st.session_state.investigation_finished_at = time.monotonic()


def _reveal() -> None:
    session = st.session_state.session
    unit = st.session_state.unit
    if session is None or unit is None or session.phase != "finished" or not isinstance(session.report, dict):
        return
    if st.session_state.runner.in_flight():
        return
    _stamp_finish()
    start = st.session_state.investigation_started_at
    end = st.session_state.investigation_finished_at
    elapsed = end - start if start is not None and end is not None and end >= start else None
    operator = st.session_state.operator
    history = list(operator.events) if operator is not None else []
    with st.session_state.runner.lock:
        result = evaluate_investigation(
            unit,
            session.report,
            session.dispatcher.evidence_log(),
            injection_history=history,
            model_calls=session.model_calls,
            elapsed_s=elapsed,
        )
    st.session_state.revealed = {"run_id": session.run_id, "result": result}


def _render_evaluation(session, snapshot: dict) -> None:
    if session is None:
        st.markdown("<div class='note'>No investigation is loaded.</div>", unsafe_allow_html=True)
        return
    if session.phase == "api_error":
        failure = snapshot["failure"] or {}
        message = failure.get("message") or "The model request failed."
        preserved = failure.get("experiments_preserved")
        st.markdown(f"<div class='feed-value'>{_line(message)}</div>", unsafe_allow_html=True)
        if preserved is not None:
            st.markdown(
                f"<div class='note'>Completed experiments kept: {_line(preserved)}</div>",
                unsafe_allow_html=True,
            )
        return
    if snapshot["review"] is None and snapshot["report"] is None:
        st.markdown("<div class='note'>No evaluation has been recorded.</div>", unsafe_allow_html=True)
        _render_ground_truth(session)
        return
    _render_commissioning(session, snapshot)
    report = snapshot["report"] or {}
    for item in report.get("evidence_based_restrictions") or []:
        if isinstance(item, dict) and item.get("statement"):
            st.markdown(f"<div class='feed-value'>{_line(item['statement'])}</div>", unsafe_allow_html=True)
    for item in report.get("remaining_uncertainties") or []:
        if isinstance(item, str):
            st.markdown(f"<div class='note'>{_line(item)}</div>", unsafe_allow_html=True)
    _render_ground_truth(session)


_STATUS = {
    "correct": "Correct",
    "incorrect": "Incorrect",
    "insufficient_evidence": "Insufficient evidence",
    "not_required": "Not required",
    "verified": "Verified",
    "not_restored": "Not restored",
    "rejected": "Rejected by protection",
    "measured": "Measured",
}


def _render_ground_truth(session) -> None:
    frozen = session is not None and session.phase == "finished" and isinstance(session.report, dict)
    st.button(
        "Reveal Ground Truth",
        on_click=_reveal,
        disabled=not frozen or st.session_state.runner.in_flight(),
    )
    if not frozen:
        st.markdown(
            "<div class='note'>Ground truth stays hidden until the investigation has ended and the report is frozen.</div>",
            unsafe_allow_html=True,
        )
        return
    revealed = st.session_state.revealed
    if not isinstance(revealed, dict) or revealed.get("run_id") != session.run_id:
        st.markdown(
            "<div class='note'>The report is frozen. Ground truth is still withheld.</div>",
            unsafe_allow_html=True,
        )
        return
    result = revealed["result"]
    st.markdown("<div class='feed-label'>Control mapping</div>", unsafe_allow_html=True)
    accuracy = result["mapping"]["accuracy"]
    st.markdown(
        f"<div class='feed-value'>Accuracy {accuracy:.2f} ({result['mapping']['correct']} of {result['mapping']['compared']} exact role matches)</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(pd.DataFrame(comparison_table(result)), use_container_width=True, hide_index=True)
    diagnosis = result["fault_diagnosis"]
    injected = diagnosis["injected_fault"] if diagnosis["injected_fault"] else "none"
    st.markdown("<div class='feed-label'>Fault diagnosis</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='feed-value'>{_line(_STATUS.get(diagnosis['status'], diagnosis['status']))}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='note'>Injected fault: {_line(injected)}. Diagnosis source: {_line(diagnosis['source'])}.</div>",
        unsafe_allow_html=True,
    )
    if diagnosis.get("diagnosis"):
        st.markdown(f"<div class='note'>{_line(diagnosis['diagnosis'])}</div>", unsafe_allow_html=True)
    action = result["corrective_action"]
    st.markdown("<div class='feed-label'>Corrective action</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='feed-value'>{_line(_STATUS.get(action['status'], action['status']))}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"<div class='note'>{_line(action['detail'])}</div>", unsafe_allow_html=True)
    performance = result["operating_performance"]
    st.markdown("<div class='feed-label'>Operating benchmark</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='note'>{_line(performance['method'])}</div>", unsafe_allow_html=True)
    _render_benchmark_numbers(performance)
    safety = result["safety"]
    st.markdown("<div class='feed-label'>Safety record</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='note'>"
        f"Invalid requests {_line(safety['invalid_requests'])}. "
        f"Blocked actions {_line(safety['blocked_actions'])}. "
        f"Protective trips {_line(safety['protective_trips'])}. "
        f"Unsafe transitions {_line(safety['unsafe_transitions'])}."
        "</div>",
        unsafe_allow_html=True,
    )
    efficiency = result["experiment_efficiency"]
    calls = efficiency["model_calls"] if efficiency["model_calls_status"] == "measured" else "Insufficient evidence"
    elapsed = efficiency["elapsed_s"] if efficiency["elapsed_status"] == "measured" else "Insufficient evidence"
    if isinstance(elapsed, float):
        elapsed = f"{elapsed:.1f} s"
    st.markdown("<div class='feed-label'>Experiment efficiency</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='note'>"
        f"Experiments {_line(efficiency['experiments'])}. "
        f"Model calls {_line(calls)}. "
        f"Elapsed {_line(elapsed)}."
        "</div>",
        unsafe_allow_html=True,
    )
    retained = result["retained"]
    final_fault = retained["final_fault"] or "none"
    st.markdown("<div class='feed-label'>Retained configuration</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='note'>Final fault: {_line(final_fault)}. Machine { _line(retained['machine_id']) }.</div>",
        unsafe_allow_html=True,
    )


def _render_benchmark_numbers(performance: dict) -> None:
    agent_status = performance["agent_status"]
    if agent_status == "measured" and performance["agent_utility"] is not None:
        agent_text = f"{performance['agent_utility']:.3f}"
    elif agent_status == "rejected":
        agent_text = "Rejected by protection"
    else:
        agent_text = "Insufficient evidence"
    reference = performance["reference_utility"]
    reference_text = "Insufficient evidence" if reference is None else f"{reference:.3f}"
    ratio = performance["ratio"]
    ratio_text = "Insufficient evidence" if ratio is None else f"{ratio * 100:.1f} percent ({ratio:.3f})"
    st.markdown(
        "<div class='note'>"
        f"Agent utility { _line(agent_text) }. "
        f"Grid reference utility { _line(reference_text) }. "
        f"Ratio { _line(ratio_text) }."
        "</div>",
        unsafe_allow_html=True,
    )
    if isinstance(performance.get("reference_settings"), dict):
        rendered = ", ".join(
            f"{name} {performance['reference_settings'][name]:.0f}" for name in ("A", "B", "C", "D")
        )
        st.markdown(f"<div class='note'>Grid reference settings: {_line(rendered)}.</div>", unsafe_allow_html=True)


@st.fragment(run_every="1s")
def _live_fragment() -> None:
    runner: InvestigationRunner = st.session_state.runner
    session = st.session_state.session
    if runner.completed_steps != st.session_state.step_seen:
        st.session_state.step_seen = runner.completed_steps
        if runner.error_code:
            st.session_state.operator_note = "The model request failed before a result was applied."
            runner.error_code = None
        if session is not None and session.phase in TERMINAL_PHASES:
            st.session_state.running = False
        st.rerun()
    if (
        st.session_state.running
        and not st.session_state.paused
        and not st.session_state.halted
        and session is not None
        and session.phase not in TERMINAL_PHASES
        and not runner.in_flight()
    ):
        runner.start(session)
    if not runner.in_flight() or runner.started_at is None:
        return
    elapsed = time.monotonic() - runner.started_at
    if runner.cancel.is_set():
        message = (
            f"Stop requested {elapsed:.0f}s ago. The open model request is still running and cannot be cut off. "
            "Controls are already at zero. The returned action will be discarded."
        )
    else:
        message = (
            f"Model request in progress for {elapsed:.0f}s. One request is sent at a time. "
            f"The client waits up to {REQUEST_TIMEOUT_S:.0f}s, and a transient failure is retried at most {MAX_API_ATTEMPTS - 1} times."
        )
    st.markdown(f"<div class='wait'>{message}</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="BLACKBOX", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(css(), unsafe_allow_html=True)
    _ensure_state()
    _prepare_client()
    unit = st.session_state.unit
    with st.session_state.runner.lock:
        observation = None if unit is None else unit.observe()
    observation, snapshot = _snapshot(observation)
    _stamp_finish()
    _render_header(observation, snapshot)
    _live_fragment()
    _render_controls()
    _render_body(observation, snapshot)
    _render_tabs(snapshot)


if __name__ == "__main__":
    main()
