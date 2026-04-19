from __future__ import annotations

import datetime as _dt
import os
import sqlite3
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool

from ..config import load_config

# Short window inside which a duplicate log is suppressed (see _is_duplicate).
_DEDUP_WINDOW_SECONDS = 60


# ---------------------------------------------------------------------------
# DB plumbing
# ---------------------------------------------------------------------------


def _db_path() -> Path:
    """Resolve the workouts DB path. Honour an env override for tests."""
    override = os.getenv("FITNESS_AGENT_WORKOUTS_DB", "").strip()
    if override:
        return Path(override)
    return load_config().workouts_db_path


def _connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS workouts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            date       TEXT    NOT NULL,
            exercise   TEXT    NOT NULL,
            sets       INTEGER NOT NULL,
            reps       INTEGER NOT NULL,
            weight_kg  REAL,
            notes      TEXT,
            created_at TEXT    NOT NULL
        )
        """
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS ix_workouts_exercise_date "
        "ON workouts(exercise, date)"
    )
    con.commit()
    return con


def _normalize_exercise(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _today_iso() -> str:
    return _dt.date.today().isoformat()


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _is_duplicate(
    con: sqlite3.Connection,
    *,
    date: str,
    exercise: str,
    sets: int,
    reps: int,
    weight_kg: float | None,
) -> bool:
    """True if an identical row was inserted within the dedup window.

    Catches the case where the model retries a tool call after a validation
    hiccup and re-inserts the same workout.
    """
    cutoff = (
        _dt.datetime.now(_dt.timezone.utc)
        - _dt.timedelta(seconds=_DEDUP_WINDOW_SECONDS)
    ).isoformat(timespec="seconds")
    row = con.execute(
        """
        SELECT 1 FROM workouts
        WHERE date=? AND exercise=? AND sets=? AND reps=?
          AND ((weight_kg IS NULL AND ? IS NULL) OR weight_kg = ?)
          AND created_at >= ?
        LIMIT 1
        """,
        (date, exercise, sets, reps, weight_kg, weight_kg, cutoff),
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Public helper used by /workouts CLI command (bypasses the LLM)
# ---------------------------------------------------------------------------


def fetch_workouts(
    exercise: str | None = None,
    days: int = 30,
    limit: int = 20,
) -> list[dict]:
    """Return recent workouts as plain dicts. Used directly by the CLI."""
    since = (_dt.date.today() - _dt.timedelta(days=max(1, days))).isoformat()
    con = _connect()
    try:
        if exercise:
            cur = con.execute(
                """
                SELECT date, exercise, sets, reps, weight_kg, notes
                FROM workouts
                WHERE date >= ? AND exercise = ?
                ORDER BY date DESC, id DESC
                LIMIT ?
                """,
                (since, _normalize_exercise(exercise), max(1, limit)),
            )
        else:
            cur = con.execute(
                """
                SELECT date, exercise, sets, reps, weight_kg, notes
                FROM workouts
                WHERE date >= ?
                ORDER BY date DESC, id DESC
                LIMIT ?
                """,
                (since, max(1, limit)),
            )
        return [dict(row) for row in cur.fetchall()]
    finally:
        con.close()


def _format_workout_rows(rows: list[dict]) -> str:
    if not rows:
        return "(no workouts found)"
    lines = ["date        exercise                sets x reps  weight   notes"]
    for r in rows:
        w = "" if r.get("weight_kg") is None else f"{r['weight_kg']:>6g}kg"
        n = (r.get("notes") or "").replace("\n", " ")[:40]
        lines.append(
            f"{r['date']:10s}  {r['exercise']:22s}  {r['sets']:>3d} x {r['reps']:<3d}   {w:<8s} {n}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def log_workout(
    exercise: Annotated[str, "Exercise name, e.g. 'back squat', 'bench press'"],
    sets: Annotated[int, "Number of sets performed (positive integer)"],
    reps: Annotated[int, "Number of reps per set (positive integer)"],
    weight_kg: Annotated[
        float | None,
        "Weight in kilograms. Omit for bodyweight exercises.",
    ] = None,
    date: Annotated[
        str | None,
        "ISO date 'YYYY-MM-DD'. Defaults to today when omitted.",
    ] = None,
    notes: Annotated[
        str | None,
        "Optional short note (RPE, PR attempt, injury flare, etc.)",
    ] = None,
) -> str:
    """Log one workout set-group to the user's personal workout history.

    Use this whenever the user reports they performed a specific exercise
    (sets, reps, weight). Returns a short confirmation string.
    """
    if sets < 1:
        return "error: sets must be a positive integer."
    if reps < 1:
        return "error: reps must be a positive integer."
    if weight_kg is not None and weight_kg < 0:
        return "error: weight_kg cannot be negative."

    normalized = _normalize_exercise(exercise)
    if not normalized:
        return "error: exercise name is required."

    iso_date = (date or _today_iso()).strip()
    try:
        _dt.date.fromisoformat(iso_date)
    except ValueError:
        return f"error: date {date!r} is not a valid ISO date (YYYY-MM-DD)."

    con = _connect()
    try:
        if _is_duplicate(
            con,
            date=iso_date,
            exercise=normalized,
            sets=sets,
            reps=reps,
            weight_kg=weight_kg,
        ):
            return (
                f"already logged: {sets}x{reps} {normalized} "
                f"{'' if weight_kg is None else f'@ {weight_kg}kg '}"
                f"on {iso_date}"
            )
        con.execute(
            """
            INSERT INTO workouts (date, exercise, sets, reps, weight_kg, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                iso_date,
                normalized,
                int(sets),
                int(reps),
                None if weight_kg is None else float(weight_kg),
                (notes or None),
                _now_iso(),
            ),
        )
        con.commit()
    finally:
        con.close()

    weight_str = "" if weight_kg is None else f" @ {weight_kg}kg"
    notes_str = f" ({notes})" if notes else ""
    return f"logged: {sets}x{reps} {normalized}{weight_str} on {iso_date}{notes_str}"


@tool
def get_workout_history(
    exercise: Annotated[
        str | None,
        "If set, filter to this exercise (case-insensitive). Otherwise show all.",
    ] = None,
    days: Annotated[
        int, "How many days back to look (default 30)."
    ] = 30,
    limit: Annotated[
        int, "Maximum rows to return (default 20)."
    ] = 20,
) -> str:
    """Return the user's recent workout log as a compact text table.

    Use this when the user asks about their training history, past
    performance on a lift, recent frequency, or progress over time.
    """
    rows = fetch_workouts(exercise=exercise, days=days, limit=limit)
    header = (
        f"workouts in the last {days} day(s)"
        + (f" for {_normalize_exercise(exercise)!r}" if exercise else "")
        + f" (up to {limit}):"
    )
    return header + "\n" + _format_workout_rows(rows)
