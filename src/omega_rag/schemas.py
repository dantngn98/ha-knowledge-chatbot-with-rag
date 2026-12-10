"""Structured-output schemas.

The model must return JSON matching one of these models. The harness sends the JSON
Schema to the API (strict mode when supported) and validates the reply with Pydantic.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "not_found", "out_of_scope"] = Field(
        description="answered: the sources contain the answer. not_found: they do not. "
                    "out_of_scope: the question asks for patient-specific clinical advice or is unrelated to Starkey products.")
    answer: str = Field(description="Concise answer for a hearing care professional. Empty if status is not 'answered'.")
    citations: list[int] = Field(description="The id attributes of the <source> blocks that support the answer. "
                                             "At least one when answered; empty otherwise.")


class BaselineAnswer(BaseModel):
    """Prompting-only baseline: same role, no sources, so no citations."""
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "dont_know"]
    answer: str


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    correctness: Literal[0, 1, 2] = Field(
        description="2 = matches the expected answer including needed qualifiers; 1 = partly right "
                    "(wrong unit, missing qualifier, right value without identifying it); 0 = wrong, "
                    "non-committal, or abstains when an answer exists. For unanswerable questions, a "
                    "correct abstention scores 2 and any specific answer scores 0.")
    rationale: str = Field(description="One sentence explaining the score.")


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON Schema adjusted for OpenAI strict structured outputs:
    every object closes additionalProperties and lists all properties as required."""
    schema = model.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for k in ("title", "default"):
                node.pop(k, None)
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema
