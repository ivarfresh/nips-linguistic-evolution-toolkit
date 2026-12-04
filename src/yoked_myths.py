"""Yoked partner-myth schedules and strict context-window myth capping.

Used by the read-without-writing condition (D015), where agents play live
repeated Trust Games with standard 3-round game memory (no myth-writing calls)
and read partner myths yoked from a matched baseline run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from src.experiment_condition import digest


YOKED_MYTH_HEADER = "Here is a myth written by another agent:\n"
DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT = 3


def resolve_schedule_path(schedule_path: str | Path) -> Path:
    path = Path(schedule_path)
    if path.is_absolute() or path.exists():
        return path
    repo_root = Path(__file__).resolve().parent.parent
    candidate = repo_root / path
    if candidate.exists():
        return candidate
    return path


def load_yoked_myth_schedule(
    schedule_path: str | Path,
    schedule_key: str,
) -> tuple[dict[str, Any], str, tuple[str, ...]]:
    """Load one named yoked-myth schedule entry and its canonical SHA-256."""
    if not schedule_path:
        raise ValueError("yoked_myth_schedule_path is required")
    if not schedule_key:
        raise ValueError("yoked_myth_schedule_key is required")

    resolved = resolve_schedule_path(schedule_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Yoked myth schedule file not found: {resolved}")

    payload = json.loads(resolved.read_text(encoding="utf-8"))
    schedules = payload.get("schedules")
    if not isinstance(schedules, dict) or schedule_key not in schedules:
        raise KeyError(
            f"Yoked myth schedule key {schedule_key!r} not found in {resolved}"
        )

    entry = schedules[schedule_key]
    if not isinstance(entry, dict):
        raise ValueError(f"Invalid yoked myth schedule entry for {schedule_key!r}")

    rounds = entry.get("rounds")
    if not isinstance(rounds, dict) or not rounds:
        raise ValueError(f"Yoked myth schedule {schedule_key!r} has no rounds")

    known_texts: set[str] = set()
    for round_key, per_agent in rounds.items():
        if not isinstance(per_agent, dict):
            raise ValueError(
                f"Invalid round map for {schedule_key!r} round {round_key!r}"
            )
        for agent_id, item in per_agent.items():
            if item is None:
                continue
            if not isinstance(item, dict):
                raise ValueError(
                    f"Invalid myth item for {schedule_key!r} round {round_key!r} {agent_id!r}"
                )
            myth = item.get("myth")
            if not isinstance(myth, str) or not myth.strip():
                raise ValueError(
                    f"Empty yoked myth for {schedule_key!r} round {round_key!r} {agent_id!r}"
                )
            known_texts.add(myth.strip())

    if not known_texts:
        raise ValueError(f"Yoked myth schedule {schedule_key!r} contains no myth text")

    # Sort longest-first so prefix matching is always unambiguous.
    ordered_texts = tuple(sorted(known_texts, key=len, reverse=True))
    return entry, digest(entry), ordered_texts


def format_yoked_myth_prompt(bare_game_prompt: str, myth_text: str) -> str:
    """Prepend a yoked partner myth cleanly before the game prompt."""
    clean_myth = myth_text.strip()
    if not clean_myth:
        raise ValueError("Yoked myth text cannot be empty")
    return f"{YOKED_MYTH_HEADER}{clean_myth}\n\n{bare_game_prompt}"


def strip_yoked_myth_prefix(
    content: str,
    known_myths: Iterable[str],
) -> tuple[str, bool]:
    """Strip an exact yoked-myth prefix from a stored game prompt.

    Matching against the exact scheduled myth texts preserves multi-paragraph
    myths cleanly without fragile newline splitting or placeholders.
    """
    if not isinstance(content, str) or not content.startswith(YOKED_MYTH_HEADER):
        return content, False
    for myth_text in known_myths:
        prefix = f"{YOKED_MYTH_HEADER}{myth_text}\n\n"
        if content.startswith(prefix):
            return content[len(prefix):], True
    return content, False


def count_yoked_myths_in_messages(
    messages: list[dict[str, Any]],
    known_myths: Iterable[str],
) -> int:
    """Count stored user messages that still carry a yoked myth prefix."""
    known = tuple(known_myths)
    count = 0
    for msg in messages[1:]:
        if msg.get("role") != "user":
            continue
        _, matched = strip_yoked_myth_prefix(msg.get("content", ""), known)
        if matched:
            count += 1
    return count


def prune_yoked_myths_in_messages(
    messages: list[dict[str, Any]],
    max_myths_in_context: int,
    current_has_yoked: bool,
    known_myths: Iterable[str],
) -> int:
    """Enforce a strict cap on yoked myths visible in chat memory + current prompt.

    Idempotently strips the yoked myth prefix from the oldest stored user prompt(s)
    in ``messages[1:]`` while leaving the underlying game prompt and assistant reply
    intact. Safe across retries and checkpoint/resume.
    """
    if max_myths_in_context is None or max_myths_in_context <= 0:
        return 0
    known = tuple(known_myths)
    current_slot = 1 if current_has_yoked else 0
    stored = count_yoked_myths_in_messages(messages, known)
    stripped_count = 0
    if stored + current_slot <= max_myths_in_context:
        return 0

    for msg in messages[1:]:
        if stored + current_slot <= max_myths_in_context:
            break
        if msg.get("role") != "user":
            continue
        stripped, matched = strip_yoked_myth_prefix(msg.get("content", ""), known)
        if matched:
            msg["content"] = stripped
            stored -= 1
            stripped_count += 1
    return stripped_count
