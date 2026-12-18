"""Run a BLACKBOX investigation from the terminal.

Live commands call Grok. Smoke mode does not.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys

from agent import (
    DEFAULT_MAX_EXPERIMENTS,
    DEFAULT_MAX_MODEL_CALLS,
    REQUEST_TIMEOUT_S,
    AgentSession,
)
from simulator import OperatorConsole, ProductionUnit

SMOKE_LABEL = "DETERMINISTIC SIMULATOR SMOKE TEST — not a live Grok agent"
LIVE_BASE_URL = "https://api.grok.com/v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BLACKBOX autonomous investigation")
    parser.add_argument("--seed", type=int, help="Operator-selected simulator seed")
    parser.add_argument("--random", action="store_true", help="Choose an operator seed locally")
    parser.add_argument("--max-experiments", type=int, default=DEFAULT_MAX_EXPERIMENTS)
    parser.add_argument("--max-model-calls", type=int, default=DEFAULT_MAX_MODEL_CALLS)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Exercise local simulator and tools. Not a live agent.",
    )
    parser.add_argument(
        "--inject-after",
        type=int,
        help="Inject a hidden fault after this many completed experiments",
    )
    parser.add_argument(
        "--fault",
        choices=["cooling_degradation", "drive_wear"],
        help="Hidden fault for the operator to inject",
    )
    args = parser.parse_args(argv)

    if args.smoke:
        record = run_smoke()
        print(record["label"])
        print(f"Saved {record['path']}")
        return 0

    if args.random and args.seed is not None:
        print("Choose either --seed or --random.")
        return 2
    if not args.random and args.seed is None:
        print("Provide --seed, --random, or --smoke.")
        return 2
    if args.max_experiments < 1 or args.max_model_calls < 1:
        print("Budgets must be at least 1.")
        return 2
    if (args.inject_after is None) != (args.fault is None):
        print("Provide both --inject-after and --fault, or neither.")
        return 2
    if args.inject_after is not None and args.inject_after < 1:
        print("Injection point must be at least 1.")
        return 2

    seed = secrets.randbits(31) if args.random else args.seed
    if args.random:
        print(f"Operator seed (not sent to the model or written to the record): {seed}")

    try:
        client, model = _live_client()
    except RuntimeError as error:
        print(error)
        return 1

    unit = ProductionUnit(seed)
    operator = None
    if args.fault is not None:
        operator = OperatorConsole(unit)
        operator.arm(args.fault, args.inject_after)
        print(
            "Operator armed a hidden action after "
            f"{args.inject_after} completed experiments."
        )
    session = AgentSession(
        unit,
        client,
        model=model,
        max_experiments=args.max_experiments,
        max_model_calls=args.max_model_calls,
        printer=print_action,
        operator=operator,
    )
    record = session.run()
    path = session.save("local_runs")
    _print_closing(record, path)
    if record["status"]["phase"] == "finished":
        return 0
    if record["status"]["phase"] == "api_error":
        return 1
    return 2


def run_smoke(directory: str = "local_runs") -> dict:
    """Local dispatcher check. This does not call Grok and does not need an API key."""
    from pathlib import Path

    from tools import ToolDispatcher

    unit = ProductionUnit(1)
    dispatcher = ToolDispatcher(unit)
    inspected = dispatcher.dispatch("inspect_machine")
    observed = dispatcher.dispatch("observe")
    rejected = dispatcher.dispatch("run_experiment", {"ticks": 0})
    experiment = dispatcher.dispatch(
        "run_experiment",
        {
            "settings": {"A": 15, "B": 15, "C": 15, "D": 15},
            "ticks": 2,
            "objective": "Smoke-test the local plant",
            "hypothesis": "Public sensors remain readable",
            "expected_outcome": "A completed local telemetry record",
        },
    )
    print_action(
        {
            "experiments_used": 1,
            "experiment_budget": 1,
            "tool": "run_experiment",
            "outcome": experiment["outcome"],
            "hypothesis": experiment["arguments"].get("hypothesis"),
            "settings": experiment["arguments"].get("settings"),
            "ticks": experiment["arguments"].get("ticks"),
            "measurements": experiment["result"]["final_observation"]["sensors"],
            "message": None,
        }
    )
    record = {
        "label": SMOKE_LABEL,
        "live_agent": False,
        "mode": "deterministic_simulator_smoke_test",
        "inspect_outcome": inspected["outcome"],
        "observe_outcome": observed["outcome"],
        "invalid_outcome": rejected["outcome"],
        "experiment_outcome": experiment["outcome"],
        "sensor_names": [item["name"] for item in inspected["result"]["sensors"]],
        "evidence_ids": [item["evidence_id"] for item in dispatcher.evidence_log()],
    }
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "smoke-test.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    record["path"] = str(path)
    return record


def _live_client():
    import os

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(override=True)
    if not os.environ.get("XAI_API_KEY"):
        raise RuntimeError("Missing XAI_API_KEY.")
    model = os.environ.get("XAI_MODEL") or "grok-4.7"
    client = OpenAI(
        api_key=os.environ["XAI_API_KEY"],
        base_url=LIVE_BASE_URL,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=0,
    )
    return client, model


def print_action(action: dict) -> None:
    budget = f"{action['experiments_used']}/{action['experiment_budget']}"
    print(f"[{budget}] {action['tool']} -> {action['outcome']}")
    if action.get("hypothesis"):
        print(f"  hypothesis: {action['hypothesis']}")
    if action.get("settings") is not None:
        print(f"  settings: {action['settings']} ticks={action.get('ticks')}")
    measurements = action.get("measurements")
    if measurements:
        rendered = ", ".join(f"{name}={_short(value)}" for name, value in measurements.items())
        print(f"  measurements: {rendered}")
    if action.get("message") and action["outcome"] not in {"completed", "protective_trip"}:
        print(f"  note: {action['message']}")


def _print_closing(record: dict, path) -> None:
    failure = record.get("failure") or {}
    if record.get("status", {}).get("phase") == "api_error":
        print("Classification: API FAILURE")
        print("This is not a commissioning decision. Completed experiments were kept.")
        print(f"Failure: {failure.get('message', 'The model request failed.')}")
        print(f"API error type: {failure.get('error_type')}")
        print(f"HTTP status: {failure.get('http_status')}")
        print(f"Attempts: {failure.get('attempts')}")
        print(f"Experiments preserved: {failure.get('experiments_preserved')}")
    else:
        print(f"Classification: {record.get('classification') or 'COMMISSIONING REFUSED'}")
        if record.get("report"):
            print("Final report:")
            print(json.dumps(record["report"], indent=2))
        else:
            print("Final report: none")
            print(f"Failure: {failure.get('message', 'No valid final report was produced.')}")
    print(f"Saved {path}")


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


if __name__ == "__main__":
    sys.exit(main())
