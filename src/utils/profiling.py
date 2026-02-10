"""
Profiling utilities for ONNX Runtime inference sessions.

Provides helpers to enable profiling, collect timing data, and generate
human-readable summaries of operator-level execution times.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import onnxruntime as ort

logger = logging.getLogger(__name__)


def end_profiling(session: ort.InferenceSession) -> Path | None:
    """End profiling on a session and return the path to the profile file.

    Args:
        session: An InferenceSession that was created with profiling enabled.

    Returns:
        Path to the JSON profiling output file, or None if profiling was not enabled.
    """
    try:
        profile_file = session.end_profiling()
        path = Path(profile_file)
        logger.info("Profiling data written to: %s", path)
        return path
    except Exception as e:
        logger.warning("Failed to end profiling: %s", e)
        return None


def load_profile(profile_path: str | Path) -> list[dict[str, Any]]:
    """Load and parse a profiling JSON file.

    Args:
        profile_path: Path to the profiling output JSON file.

    Returns:
        A list of profiling event dictionaries.
    """
    profile_path = Path(profile_path)
    with open(profile_path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    return data.get("traceEvents", data.get("events", []))


def summarize_profile(events: list[dict[str, Any]]) -> str:
    """Generate a human-readable summary of profiling events.

    Groups events by operator name and reports total and average duration.

    Args:
        events: List of profiling event dicts (from :func:`load_profile`).

    Returns:
        A formatted string summary.
    """
    op_times: dict[str, list[int]] = {}

    for event in events:
        name = event.get("name", event.get("cat", "unknown"))
        dur = event.get("dur", 0)
        if dur > 0:
            op_times.setdefault(name, []).append(dur)

    if not op_times:
        return "No profiling events with duration found."

    lines = [f"{'Operator':<40} {'Count':>6} {'Total (us)':>12} {'Avg (us)':>12}"]
    lines.append("-" * 72)

    for name, durations in sorted(op_times.items(), key=lambda x: -sum(x[1])):
        total = sum(durations)
        avg = total / len(durations)
        lines.append(f"{name:<40} {len(durations):>6} {total:>12} {avg:>12.1f}")

    return "\n".join(lines)
