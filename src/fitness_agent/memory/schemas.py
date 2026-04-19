from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FactCategory = Literal[
    "goal",        # "cut to 75kg by July"
    "stat",        # "height 178cm", "squat 1RM 160kg"
    "injury",      # "bad left knee — avoid deep squats"
    "preference",  # "dislikes running", "trains 4x/week"
    "history",     # "ran Greyskull LP for 3 months in Jan-Mar"
    "other",
]


class Fact(BaseModel):
    """One durable fact about the user."""

    category: FactCategory
    text: str = Field(
        ...,
        description="Short, specific, first-person-neutral statement.",
        min_length=3,
        max_length=200,
    )


class FactExtraction(BaseModel):
    """Exactly the JSON shape we prompt the LLM to return."""

    facts: list[Fact] = Field(default_factory=list)
