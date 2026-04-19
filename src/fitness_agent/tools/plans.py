from __future__ import annotations

import json
import re
from typing import Annotated

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

from ..config import load_config
from ..llm import WorkersAIError, chat

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_MAX_RETRIES = 1


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class PlanExercise(BaseModel):
    exercise: str = Field(..., min_length=2, max_length=80)
    sets: int = Field(..., ge=1, le=10)
    # ``reps`` is a string on purpose: "6-8", "AMRAP", "30s" are all valid.
    reps: str = Field(..., min_length=1, max_length=20)
    notes: str | None = Field(default=None, max_length=200)


class PlanDay(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    exercises: list[PlanExercise] = Field(..., min_length=1, max_length=12)


class WorkoutPlan(BaseModel):
    title: str = Field(..., min_length=3, max_length=120)
    goal: str = Field(..., min_length=3, max_length=200)
    days_per_week: int = Field(..., ge=1, le=7)
    days: list[PlanDay] = Field(..., min_length=1, max_length=7)
    overall_notes: str = Field(default="", max_length=600)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _system_prompt() -> str:
    # The schema is enumerated twice on purpose: once as an English rulebook,
    # once as a JSON skeleton. Llama follows both better than either alone.
    return """You are a fitness programming assistant. You design workout plans.

Return ONLY valid JSON. No prose, no code fences, no commentary. The JSON
MUST match this exact shape:

{
  "title": "string",
  "goal": "string",
  "days_per_week": 1-7,
  "days": [
    {
      "name": "string — e.g. 'Upper A' or 'Legs'",
      "exercises": [
        {
          "exercise": "string — e.g. 'Back squat'",
          "sets": 1-10,
          "reps": "string — e.g. '6-8', 'AMRAP', '30s'",
          "notes": "string or null"
        }
      ]
    }
  ],
  "overall_notes": "string"
}

Rules:
- "reps" is always a STRING (even for fixed rep counts like "5"). This lets
  you express ranges, AMRAP, and time-based sets uniformly.
- Each day must have at least one exercise and at most twelve.
- "days" length must equal "days_per_week".
- Honour the user's equipment and constraints. If equipment is limited,
  do not prescribe barbell work.
- If the user reports injuries, choose exercises that don't aggravate them.
"""


def _user_prompt(
    goal: str,
    days_per_week: int,
    equipment: str,
    experience: str,
    constraints: str | None,
    retry_hint: str | None,
) -> str:
    parts = [
        f"Goal: {goal}",
        f"Days per week: {days_per_week}",
        f"Equipment: {equipment}",
        f"Experience: {experience}",
    ]
    if constraints:
        parts.append(f"Constraints: {constraints}")
    if retry_hint:
        parts.append(
            "The previous JSON you returned failed validation with this "
            f"error: {retry_hint}. Fix it and return valid JSON."
        )
    parts.append("Produce the plan now as JSON.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


def _parse_plan(raw: str) -> WorkoutPlan:
    """Best-effort JSON extraction + Pydantic validation."""
    # Try exact parse first.
    try:
        return WorkoutPlan.model_validate_json(raw)
    except ValidationError:
        raise
    except Exception:
        pass

    # Fall back to first {...} block.
    match = _JSON_BLOCK_RE.search(raw)
    if not match:
        raise ValueError("no JSON object found in model output")
    return WorkoutPlan.model_validate_json(match.group(0))


def _format_plan(plan: WorkoutPlan) -> str:
    """Render a validated plan into a human-readable text table."""
    lines: list[str] = []
    lines.append(f"# {plan.title}")
    lines.append(f"Goal: {plan.goal}")
    lines.append(f"Frequency: {plan.days_per_week} day(s)/week")
    lines.append("")
    for day in plan.days:
        lines.append(f"## {day.name}")
        for ex in day.exercises:
            notes = f"  — {ex.notes}" if ex.notes else ""
            lines.append(f"  - {ex.exercise}: {ex.sets} x {ex.reps}{notes}")
        lines.append("")
    if plan.overall_notes:
        lines.append("Notes:")
        lines.append(plan.overall_notes)
    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# The tool itself
# ---------------------------------------------------------------------------


@tool
def generate_plan(
    goal: Annotated[
        str,
        "User's primary training goal, e.g. 'build muscle', 'cut to 75kg', "
        "'5k under 22 minutes'.",
    ],
    days_per_week: Annotated[
        int, "How many training days per week (1-7)."
    ],
    equipment: Annotated[
        str,
        "Available equipment, e.g. 'full gym', 'barbell + dumbbells at home', "
        "'bodyweight only'.",
    ] = "full gym",
    experience: Annotated[
        str,
        "Training experience: 'beginner', 'intermediate', or 'advanced'.",
    ] = "intermediate",
    constraints: Annotated[
        str | None,
        "Injuries, time limits, or anything else the plan must respect. "
        "Example: 'bad left knee, avoid deep squats; 45-min sessions max'.",
    ] = None,
) -> str:
    """Generate a structured workout plan tailored to the user.

    Use this when the user asks for a training plan, program, split, or
    "design me a workout". Returns a human-readable plan. If the model
    fails to produce a valid plan after one retry, returns an error
    string.
    """
    if days_per_week < 1 or days_per_week > 7:
        return "error: days_per_week must be between 1 and 7."

    cfg = load_config()
    system = _system_prompt()

    last_error: str | None = None
    for attempt in range(_MAX_RETRIES + 1):
        user_msg = _user_prompt(
            goal, days_per_week, equipment, experience, constraints, retry_hint=last_error
        )
        try:
            raw = chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                config=cfg,
                # Plans routinely run to 1-2k tokens; default 256 truncates.
                max_tokens=2048,
            )
        except WorkersAIError as exc:
            return f"error: LLM call failed ({exc})"

        try:
            plan = _parse_plan(raw)
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)[:500]
            continue

        # Final consistency check: days array length equals days_per_week.
        if len(plan.days) != plan.days_per_week:
            last_error = (
                f"len(days) {len(plan.days)} != days_per_week {plan.days_per_week}"
            )
            continue

        return _format_plan(plan)

    return (
        "error: couldn't produce a valid plan after retry. "
        f"Last error: {last_error}. Try rephrasing the goal or simplifying constraints."
    )
