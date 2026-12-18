"""Presentation for the live BLACKBOX investigation.

Every number shown here is taken from a public observation, an evidence
record, or an agent report. Display spans used by the schematic are fixed
drawing scales, not protective limits.
"""

from __future__ import annotations

import html
from typing import Mapping

import plotly.graph_objects as go

from agent import CLASSIFICATION, FORBIDDEN_RECORD_KEYS, _sanitize
from models import CONTROLS, SENSORS

SENSOR_LABELS = {
    "temperature_c": ("Temperature", "°C"),
    "pressure_bar": ("Pressure", "bar"),
    "power_kw": ("Power", "kW"),
    "output_units_min": ("Output", "units/min"),
    "vibration_mm_s": ("Vibration", "mm/s"),
    "coolant_flow_l_min": ("Coolant", "L/min"),
}

# Fixed drawing scales for the schematic only. They are not plant limits.
DISPLAY_SPAN = {
    "temperature_c": (0.0, 150.0),
    "coolant_flow_l_min": (0.0, 40.0),
    "vibration_mm_s": (0.0, 8.0),
    "output_units_min": (0.0, 100.0),
    "power_kw": (0.0, 40.0),
}

HIDDEN_WORDS = (
    "heater",
    "cooler",
    "feed",
    "drive",
    "cooling_degradation",
    "drive_wear",
    "coefficient",
    "ground_truth",
    "api_key",
    "seed",
)


def css() -> str:
    return """
    <style>
    .stApp { background: #070A0F; color: #F2F6FB; }
    [data-testid="stHeader"], header.stAppHeader { display: none; }
    [data-testid="stToolbar"] { display: none; }
    footer { display: none; }
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 100%; }
    h1, h2, h3, p, label, span { font-family: "Avenir Next", "Segoe UI", sans-serif; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #0E141D;
        border: 1px solid #243140 !important;
        border-radius: 12px;
        padding: 0.2rem 0.15rem 0.4rem;
    }
    .wordmark {
        font-size: 22px;
        letter-spacing: 0.22em;
        font-weight: 650;
        color: #F2F6FB;
        margin: 0;
    }
    .subtitle { color: #8293A8; font-size: 13px; letter-spacing: 0.04em; margin-top: 2px; }
    .status-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 10px 0 4px; }
    .status-cell {
        background: #0E141D;
        border: 1px solid #243140;
        border-radius: 12px;
        padding: 8px 12px 9px;
    }
    .status-label {
        color: #8293A8;
        font-size: 10px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .status-value { color: #F2F6FB; font-size: 14px; margin-top: 3px; font-variant-numeric: tabular-nums; }
    .tone-cyan { color: #61DDFE; }
    .tone-green { color: #4ADEA3; }
    .tone-amber { color: #FFB454; }
    .tone-red { color: #FF647C; }
    .tone-muted { color: #8293A8; }
    .meter { display: grid; grid-template-columns: 16px 1fr 42px; gap: 8px; align-items: center; margin: 4px 0; }
    .meter span, .meter em { color: #8293A8; font-style: normal; font-size: 12px; font-variant-numeric: tabular-nums; }
    .track { height: 4px; background: #131C27; border-radius: 2px; overflow: hidden; }
    .fill { height: 4px; background: #61DDFE; }
    .readout { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 12px; margin-top: 8px; }
    .readout div { color: #8293A8; font-size: 12px; font-variant-numeric: tabular-nums; }
    .readout strong { color: #F2F6FB; font-weight: 550; }
    .note { color: #8293A8; font-size: 11px; line-height: 1.4; margin-top: 8px; }
    .feed-label {
        color: #8293A8;
        font-size: 10px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 11px;
    }
    .feed-value { color: #F2F6FB; font-size: 13.5px; line-height: 1.45; white-space: pre-wrap; }
    .wait {
        color: #FFB454;
        font-size: 13px;
        border: 1px solid #243140;
        background: #131C27;
        border-radius: 10px;
        padding: 8px 12px;
        margin: 6px 0 2px;
    }
    div[class*="st-key-emergency"] button {
        background: #FF647C;
        color: #070A0F;
        border: 1px solid #FF647C;
    }
    </style>
    """


def status_strip(
    machine_id: str,
    agent_state: str,
    experiments: str,
    safety: str,
    efficiency: str,
) -> str:
    cells = (
        ("Machine", machine_id, "tone-muted"),
        ("Agent", agent_state, _agent_tone(agent_state)),
        ("Experiments", experiments, "tone-cyan"),
        ("Safety", safety, _safety_tone(safety)),
        ("Measured output per kW", efficiency, "tone-cyan"),
    )
    body = "".join(
        "<div class='status-cell'>"
        f"<div class='status-label'>{html.escape(label)}</div>"
        f"<div class='status-value {tone}'>{html.escape(value)}</div>"
        "</div>"
        for label, value, tone in cells
    )
    return f"<div class='status-grid'>{body}</div>"


def measured_efficiency(sensors: Mapping[str, float] | None) -> float | None:
    """Output per kilowatt from the current public sensors. Undefined at zero power."""
    if not sensors:
        return None
    power = sensors.get("power_kw")
    output = sensors.get("output_units_min")
    if not _finite(power) or not _finite(output) or power <= 0:
        return None
    return output / power


def safety_label(status: str | None, warning: str | None) -> str:
    if status == "protective_trip":
        return "Protective trip"
    if status == "shutdown":
        return "Stopped"
    if warning:
        return "Warning"
    if status == "running":
        return "Running"
    if status == "idle":
        return "Nominal"
    return "—"


def schematic(controls: Mapping[str, float], sensors: Mapping[str, float]) -> str:
    """Anonymous plant drawing. Control letters are not tied to a mechanism name."""
    temperature = _span_fraction(sensors.get("temperature_c"), "temperature_c")
    flow = _span_fraction(sensors.get("coolant_flow_l_min"), "coolant_flow_l_min")
    vibration = _span_fraction(sensors.get("vibration_mm_s"), "vibration_mm_s")
    output = _span_fraction(sensors.get("output_units_min"), "output_units_min")
    power = _span_fraction(sensors.get("power_kw"), "power_kw")
    shift = 0.0 if vibration is None else round(vibration * 7.0, 2)
    chamber = 18.0 if temperature is None else round(18 + temperature * 92, 2)
    pipe = 2.0 if flow is None else round(2 + flow * 7, 2)
    bus = 8.0 if power is None else round(8 + power * 70, 2)
    product = 0.0 if output is None else round(output * 86, 2)

    meters = []
    for name in CONTROLS:
        value = controls.get(name)
        width = 0.0 if not _finite(value) else max(0.0, min(100.0, float(value)))
        shown = "—" if not _finite(value) else f"{float(value):.1f}"
        meters.append(
            "<div class='meter'>"
            f"<span>{name}</span>"
            f"<div class='track'><div class='fill' style='width:{width:.1f}%'></div></div>"
            f"<em>{shown}</em></div>"
        )
    readings = []
    for name in SENSORS:
        label, unit = SENSOR_LABELS[name]
        value = sensors.get(name)
        shown = "—" if not _finite(value) else f"{float(value):.2f}"
        readings.append(f"<div>{html.escape(label)} <strong>{shown} {html.escape(unit)}</strong></div>")

    drawing = f"""
    <svg viewBox="0 0 320 430" width="100%" role="img" aria-label="Anonymous production unit">
      <rect x="1" y="1" width="318" height="428" rx="12" fill="#131C27" stroke="#243140"/>
      <line x1="28" y1="28" x2="{28 + bus:.1f}" y2="28" stroke="#61DDFE" stroke-width="2"/>
      <line x1="28" y1="28" x2="250" y2="28" stroke="#243140" stroke-width="1"/>
      <path d="M40 28 V78 H150" fill="none" stroke="#243140" stroke-width="{pipe:.1f}" stroke-linecap="square"/>
      <rect x="108" y="78" width="104" height="150" rx="10" fill="#0E141D" stroke="#243140"/>
      <rect x="116" y="{220 - chamber:.1f}" width="88" height="{chamber:.1f}" fill="#61DDFE" opacity="0.22"/>
      <rect x="116" y="86" width="88" height="134" fill="none" stroke="#243140"/>
      <g transform="translate({shift:.2f} 0)">
        <rect x="214" y="118" width="72" height="72" rx="8" fill="#0E141D" stroke="#243140"/>
        <circle cx="250" cy="154" r="16" fill="none" stroke="#8293A8" stroke-width="2"/>
        <line x1="250" y1="154" x2="262" y2="146" stroke="#F2F6FB" stroke-width="2"/>
      </g>
      <path d="M160 228 H250" fill="none" stroke="#243140" stroke-width="6"/>
      <path d="M46 250 H108" fill="none" stroke="#243140" stroke-width="{pipe:.1f}"/>
      <rect x="108" y="300" width="{product:.1f}" height="10" fill="#4ADEA3" opacity="0.85"/>
      <rect x="108" y="300" width="86" height="10" fill="none" stroke="#243140"/>
      <text x="16" y="418" fill="#8293A8" font-size="11" font-family="sans-serif">A B C D are unnamed setpoints</text>
    </svg>
    """
    note = (
        "Chamber, pipe, shaft, and output marks use fixed display spans "
        "(0–150 °C, 0–40 L/min, 0–8 mm/s, 0–100 units/min, 0–40 kW). "
        "Those spans are not protective limits."
    )
    return (
        drawing
        + "".join(meters)
        + f"<div class='readout'>{''.join(readings)}</div>"
        + f"<div class='note'>{html.escape(note)}</div>"
    )


def telemetry_rows(evidence: list[dict]) -> list[dict]:
    rows: list[dict] = []
    sample_index = 0
    for record in evidence:
        if not isinstance(record, dict) or record.get("tool") != "run_experiment":
            continue
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        samples = result.get("telemetry") if isinstance(result.get("telemetry"), list) else []
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            observation = sample.get("observation") if isinstance(sample.get("observation"), dict) else {}
            sensors = observation.get("sensors") if isinstance(observation.get("sensors"), dict) else {}
            if not any(_finite(sensors.get(name)) for name in SENSORS):
                continue
            sample_index += 1
            row = {
                "sample": sample_index,
                "evidence_id": record.get("evidence_id"),
                "tick": sample.get("tick"),
                "t_s": sample.get("t_s"),
                "warning": sample.get("warning") if isinstance(sample.get("warning"), str) else None,
            }
            for name in SENSORS:
                value = sensors.get(name)
                row[name] = float(value) if _finite(value) else None
            rows.append(row)
    return rows


def sensor_figure(rows: list[dict], sensor: str) -> go.Figure:
    label, unit = SENSOR_LABELS[sensor]
    figure = _base_figure(height=176, title=f"{label} ({unit})")
    points = [row for row in rows if _finite(row.get(sensor))]
    if not points:
        figure.add_annotation(
            text="No measured samples",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"color": "#8293A8", "size": 12},
        )
        return figure
    custom = [[row.get("evidence_id"), row.get("tick"), row.get("t_s")] for row in points]
    figure.add_trace(
        go.Scatter(
            x=[row["sample"] for row in points],
            y=[row[sensor] for row in points],
            mode="lines",
            line={"color": "#61DDFE", "width": 1.6},
            customdata=custom,
            hovertemplate=(
                "evidence %{customdata[0]}<br>tick %{customdata[1]}"
                "<br>%{y:.3f} " + unit + "<extra></extra>"
            ),
        )
    )
    seen: set[object] = set()
    for row in points:
        evidence_id = row.get("evidence_id")
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        figure.add_vline(
            x=row["sample"],
            line_width=1,
            line_color="#243140",
        )
    figure.update_xaxes(title_text="sample")
    figure.update_yaxes(title_text=unit)
    return figure


def relationship_figure(report: dict | None) -> go.Figure | None:
    roles = _roles(report)
    if not roles:
        return None
    figure = _base_figure(height=260, title="Agent-reported role confidence")
    figure.add_trace(
        go.Bar(
            x=[item["control"] for item in roles],
            y=[item["confidence"] for item in roles],
            marker={"color": "#61DDFE"},
            text=[item["inferred_function"] for item in roles],
            hovertemplate="%{x}<br>%{text}<br>confidence %{y:.2f}<extra></extra>",
        )
    )
    figure.update_yaxes(title_text="confidence", range=[0, 1])
    figure.update_xaxes(title_text="control")
    return figure


def dependency_lines(report: dict | None) -> list[str]:
    if not isinstance(report, dict):
        return []
    lines = []
    for item in report.get("inferred_dependencies") or []:
        if not isinstance(item, dict) or not isinstance(item.get("statement"), str):
            continue
        confidence = item.get("confidence")
        cited = item.get("supporting_experiment_ids") or []
        suffix = ""
        if _finite(confidence):
            suffix += f" (confidence {float(confidence):.2f})"
        if cited:
            suffix += f" [experiments {', '.join(str(value) for value in cited)}]"
        lines.append(item["statement"] + suffix)
    return lines


def feed_blocks(
    actions: list[dict] | None,
    report: dict | None,
    review: dict | None,
    *,
    waiting: bool = False,
    stop_pending: bool = False,
    failure: dict | None = None,
) -> list[tuple[str, str]]:
    actions = [_sanitize(item) for item in actions or [] if isinstance(item, dict)]
    report = _sanitize(report) if isinstance(report, dict) else None
    review = _sanitize(review) if isinstance(review, dict) else None
    failure = _sanitize(failure) if isinstance(failure, dict) else None
    objective = _latest(actions, "objective")
    hypothesis = _latest(actions, "hypothesis")
    expected = _latest(actions, "expected_outcome")
    requested = _latest_request(actions)
    measured = _latest_measurement(actions)
    if stop_pending:
        status = "Stop requested. The open model request cannot be interrupted, and its action will not be applied."
    elif waiting:
        status = "Model request in progress."
    elif failure and failure.get("message"):
        status = str(failure["message"])
    elif actions:
        last = actions[-1]
        status = f"{last.get('tool') or 'action'} · {last.get('outcome') or '—'}"
        if last.get("message") and last.get("outcome") not in {"completed"}:
            status = f"{status}\n{last['message']}"
    else:
        status = "No action yet."
    blocks = [
        ("Current objective", _text(objective)),
        ("Public hypothesis", _text(hypothesis)),
        ("Experiment requested", requested or "—"),
        ("Expected outcome", _text(expected)),
        ("Actual measured result", measured or "—"),
        ("Current action status", status),
    ]
    conclusion = _conclusion(report, review)
    if conclusion is not None:
        blocks.append(("Evidence-based conclusion", conclusion))
    confidence = report.get("overall_confidence") if isinstance(report, dict) else None
    if _finite(confidence):
        blocks.append(("Confidence", f"{float(confidence):.2f}"))
    return blocks


def evidence_rows(evidence: list[dict]) -> list[dict]:
    rows = []
    for record in _sanitize(evidence):
        if not isinstance(record, dict):
            continue
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        observation = result.get("final_observation") if isinstance(result.get("final_observation"), dict) else {}
        sensors = observation.get("sensors") if isinstance(observation.get("sensors"), dict) else {}
        row = {
            "evidence_id": record.get("evidence_id"),
            "tool": record.get("tool"),
            "outcome": record.get("outcome"),
        }
        for name in SENSORS:
            value = sensors.get(name)
            row[name] = round(float(value), 3) if _finite(value) else None
        rows.append(row)
    return rows


def evidence_detail(record: dict | None) -> dict:
    cleaned = _sanitize(record) if isinstance(record, dict) else {}
    arguments = cleaned.get("arguments") if isinstance(cleaned.get("arguments"), dict) else {}
    result = cleaned.get("result") if isinstance(cleaned.get("result"), dict) else {}
    observation = result.get("final_observation") if isinstance(result.get("final_observation"), dict) else {}
    if not observation and isinstance(result.get("observation"), dict):
        observation = result["observation"]
    sensors = observation.get("sensors") if isinstance(observation.get("sensors"), dict) else {}
    return {
        "evidence_id": cleaned.get("evidence_id"),
        "tool": cleaned.get("tool"),
        "outcome": cleaned.get("outcome"),
        "settings": arguments.get("settings") if isinstance(arguments.get("settings"), dict) else None,
        "ticks": arguments.get("ticks"),
        "objective": arguments.get("objective") or result.get("objective"),
        "hypothesis": arguments.get("hypothesis") or result.get("hypothesis"),
        "expected_outcome": arguments.get("expected_outcome") or result.get("expected_outcome"),
        "sensors": {name: sensors.get(name) for name in SENSORS if name in sensors},
        "comparison": result.get("comparison") if isinstance(result.get("comparison"), dict) else None,
        "message": result.get("message"),
        "events": result.get("events") if isinstance(result.get("events"), list) else [],
    }


def current_warning(evidence: list[dict], tick: int | None) -> str | None:
    warning = None
    warning_tick = None
    for row in telemetry_rows(evidence):
        if row.get("warning"):
            warning = row["warning"]
            warning_tick = row.get("tick")
    if warning and tick is not None and warning_tick == tick:
        return warning
    return None


def contains_hidden_language(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in HIDDEN_WORDS)


def _conclusion(report: dict | None, review: dict | None) -> str | None:
    parts = []
    if isinstance(review, dict) and review.get("classification"):
        parts.append(f"Independent review: {review['classification']}")
        reasons = [item for item in review.get("reasons") or [] if isinstance(item, str)]
        parts.extend(reasons)
    if isinstance(report, dict) and report.get("commissioning_recommendation"):
        token = report["commissioning_recommendation"]
        parts.append(f"Agent recommendation: {CLASSIFICATION.get(token, token)}")
    return "\n".join(parts) if parts else None


def _latest(actions: list[dict], key: str):
    for action in reversed(actions):
        value = action.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _latest_request(actions: list[dict]) -> str | None:
    for action in reversed(actions):
        settings = action.get("settings")
        if not isinstance(settings, dict):
            continue
        parts = []
        for name in CONTROLS:
            value = settings.get(name)
            if _finite(value):
                parts.append(f"{name} {float(value):.1f}")
        if not parts:
            continue
        ticks = action.get("ticks")
        duration = f" for {ticks} ticks" if isinstance(ticks, int) and not isinstance(ticks, bool) else ""
        return ", ".join(parts) + duration
    return None


def _latest_measurement(actions: list[dict]) -> str | None:
    for action in reversed(actions):
        measurements = action.get("measurements")
        if not isinstance(measurements, dict):
            continue
        parts = []
        for name in SENSORS:
            value = measurements.get(name)
            if _finite(value):
                label, unit = SENSOR_LABELS[name]
                parts.append(f"{label} {float(value):.3f} {unit}")
        if parts:
            return "\n".join(parts)
    return None


def _roles(report: dict | None) -> list[dict]:
    if not isinstance(report, dict):
        return []
    roles = []
    for item in report.get("inferred_control_roles") or []:
        if not isinstance(item, dict):
            continue
        control = item.get("control")
        confidence = item.get("confidence")
        function = item.get("inferred_function")
        if control not in CONTROLS or not _finite(confidence) or not isinstance(function, str):
            continue
        roles.append(
            {
                "control": control,
                "confidence": float(confidence),
                "inferred_function": function,
            }
        )
    return roles


def _text(value) -> str:
    if value is None:
        return "—"
    return str(value)


def _span_fraction(value, sensor: str) -> float | None:
    if not _finite(value):
        return None
    low, high = DISPLAY_SPAN[sensor]
    if high <= low:
        return None
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf")


def _base_figure(height: int, title: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        title={"text": title, "font": {"size": 13, "color": "#F2F6FB"}, "x": 0, "xanchor": "left"},
        paper_bgcolor="#0E141D",
        plot_bgcolor="#0E141D",
        font={"color": "#8293A8", "size": 11, "family": "Avenir Next, Segoe UI, sans-serif"},
        margin={"l": 52, "r": 12, "t": 36, "b": 32},
        height=height,
        showlegend=False,
        hoverlabel={"bgcolor": "#131C27", "bordercolor": "#243140", "font": {"color": "#F2F6FB"}},
    )
    figure.update_xaxes(gridcolor="#1B2836", zeroline=False, showline=False)
    figure.update_yaxes(gridcolor="#1B2836", zeroline=False, showline=False)
    return figure


def _agent_tone(state: str) -> str:
    if state in {"Waiting for model", "Stop requested"}:
        return "tone-amber"
    if state in {"Refused", "API failure"}:
        return "tone-red"
    if state == "Finished":
        return "tone-green"
    if state == "Paused":
        return "tone-amber"
    return "tone-cyan"


def _safety_tone(label: str) -> str:
    if label == "Protective trip":
        return "tone-red"
    if label in {"Stopped", "Warning"}:
        return "tone-amber"
    if label == "Nominal":
        return "tone-green"
    if label == "Running":
        return "tone-cyan"
    return "tone-muted"


def dropped_keys() -> frozenset[str]:
    return FORBIDDEN_RECORD_KEYS
