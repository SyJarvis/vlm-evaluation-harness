"""Versioned integration contract for process drivers; scoring remains in the task adapter."""
from __future__ import annotations

PROTOCOL_VERSION = 1
ENGINE_NAME = "vlm-evaluation-harness"
METRIC_UNITS = {
    "accuracy": "fraction",
    "relaxed_accuracy": "fraction",
    "anls": "fraction",
    "descriptive_overall": "percent",
    "reasoning_overall": "percent",
}


def describe() -> dict:
    from . import __version__
    from .tasks import ADAPTERS

    return {
        "protocol_version": PROTOCOL_VERSION,
        "engine": ENGINE_NAME,
        "version": __version__,
        "backends": ["openai_chat"],
        "tasks": sorted(ADAPTERS),
        "metric_units": METRIC_UNITS,
        "metric_direction": "higher",
        "events": "jsonl",
        "event_types": [
            "run_start",
            "start",
            "progress",
            "item",
            "stage",
            "done",
            "task_skipped",
            "run_done",
            "run_failed",
        ],
        "exit_codes": {
            "0": "all task scores valid",
            "1": "runtime failure or invalid score",
            "2": "argument or configuration error",
        },
    }
